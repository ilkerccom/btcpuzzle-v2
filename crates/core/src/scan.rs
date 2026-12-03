//! Multi-threaded CPU range scanner.
//!
//! Walks consecutive private keys k, k+1, k+2, ... by adding precomputed
//! multiples of G to a base point, with one field inversion per group of
//! points (Montgomery's trick). Each public key is hashed (compressed
//! P2PKH) and compared with the target hashes.

use crate::field::{batch_invert, Fe};
use crate::secp::{mul_g, Affine, GTable};
use crate::u256::U256;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

/// Points per batch inversion.
pub const GROUP: usize = 1024;
/// Keys per work item handed to a thread.
const CHUNK: u64 = 1 << 22;

/// The keys start, start+1, ..., start+count-1.
#[derive(Clone, Copy, Debug)]
pub struct KeyRange {
    pub start: U256,
    pub count: u128,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Hit {
    pub key: U256,
    pub hash160: [u8; 20],
}

/// Up to a handful of target hashes, with a cheap 4-byte prefilter.
pub struct Targets {
    hashes: Vec<[u8; 20]>,
    prefixes: Vec<u32>,
}

impl Targets {
    pub fn new(hashes: &[[u8; 20]]) -> Targets {
        Targets {
            hashes: hashes.to_vec(),
            prefixes: hashes
                .iter()
                .map(|h| u32::from_le_bytes(h[..4].try_into().unwrap()))
                .collect(),
        }
    }

    pub fn hashes(&self) -> &[[u8; 20]] {
        &self.hashes
    }

    #[inline(always)]
    pub fn matches(&self, h: &[u8; 20]) -> bool {
        let p = u32::from_le_bytes(h[..4].try_into().unwrap());
        for (i, &tp) in self.prefixes.iter().enumerate() {
            if tp == p && self.hashes[i] == *h {
                return true;
            }
        }
        false
    }
}

pub struct CpuScanner {
    table: GTable,
    threads: usize,
}

impl CpuScanner {
    pub fn new(threads: usize) -> CpuScanner {
        CpuScanner {
            table: GTable::new(GROUP),
            threads: threads.max(1),
        }
    }

    pub fn threads(&self) -> usize {
        self.threads
    }

    /// Scans the whole range. Returns `true` if it finished, `false` if
    /// `stop` was raised. `progress` is increased by the number of keys
    /// checked; `on_hit` is called (from worker threads) for every match.
    pub fn scan(
        &self,
        range: &KeyRange,
        targets: &Targets,
        stop: &AtomicBool,
        progress: &AtomicU64,
        on_hit: &(dyn Fn(Hit) + Sync),
    ) -> bool {
        if range.count == 0 {
            return true;
        }
        let chunks = range.count.div_ceil(CHUNK as u128);
        let chunks = u64::try_from(chunks).expect("range too large");
        let next = AtomicU64::new(0);
        std::thread::scope(|s| {
            for _ in 0..self.threads {
                s.spawn(|| {
                    let mut dx = vec![Fe::ZERO; GROUP];
                    let mut scratch = vec![Fe::ZERO; GROUP];
                    loop {
                        if stop.load(Ordering::Relaxed) {
                            return;
                        }
                        let c = next.fetch_add(1, Ordering::Relaxed);
                        if c >= chunks {
                            return;
                        }
                        let offset = c as u128 * CHUNK as u128;
                        let len = (range.count - offset).min(CHUNK as u128) as u64;
                        let (start, _) = range.start.add_u128(offset);
                        self.scan_chunk(
                            start,
                            len,
                            targets,
                            stop,
                            progress,
                            on_hit,
                            &mut dx,
                            &mut scratch,
                        );
                    }
                });
            }
        });
        !stop.load(Ordering::Relaxed)
    }

    #[allow(clippy::too_many_arguments)]
    fn scan_chunk(
        &self,
        start: U256,
        len: u64,
        targets: &Targets,
        stop: &AtomicBool,
        progress: &AtomicU64,
        on_hit: &(dyn Fn(Hit) + Sync),
        dx: &mut [Fe],
        scratch: &mut [Fe],
    ) {
        let check = |p: &Affine, key: U256| {
            let h = p.hash160_compressed();
            if targets.matches(&h) {
                on_hit(Hit { key, hash160: h });
            }
        };

        // Tiny keys could make base.x equal to a table x; use the slow path.
        if start < U256::from_u128(2 * GROUP as u128 + 2) {
            for i in 0..len {
                let (k, _) = start.add_u128(i as u128);
                if let Some(p) = mul_g(&k) {
                    check(&p, k);
                }
            }
            progress.fetch_add(len, Ordering::Relaxed);
            return;
        }

        let Some(mut base) = mul_g(&start) else {
            progress.fetch_add(len, Ordering::Relaxed);
            return;
        };
        check(&base, start);
        let mut key = start;
        let mut done: u64 = 1;
        progress.fetch_add(1, Ordering::Relaxed);
        let t = &self.table.pts;

        while done < len {
            let m = ((len - done) as usize).min(GROUP);
            for i in 0..m {
                dx[i] = t[i].x.sub(&base.x);
            }
            batch_invert(&mut dx[..m], &mut scratch[..m]);
            let mut last = base;
            for i in 0..m {
                let lambda = t[i].y.sub(&base.y).mul(&dx[i]);
                let x3 = lambda.sqr().sub(&base.x).sub(&t[i].x);
                let y3 = lambda.mul(&base.x.sub(&x3)).sub(&base.y);
                let p = Affine { x: x3, y: y3 };
                let h = p.hash160_compressed();
                if targets.matches(&h) {
                    let (k, _) = key.add_u128(i as u128 + 1);
                    on_hit(Hit { key: k, hash160: h });
                }
                last = p;
            }
            base = last;
            let (k, _) = key.add_u128(m as u128);
            key = k;
            done += m as u64;
            progress.fetch_add(m as u64, Ordering::Relaxed);
            if stop.load(Ordering::Relaxed) {
                return;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::address::decode_p2pkh;
    use std::sync::Mutex;

    fn run(range: KeyRange, keys: &[U256], threads: usize) -> Vec<Hit> {
        let hashes: Vec<[u8; 20]> = keys
            .iter()
            .map(|k| mul_g(k).unwrap().hash160_compressed())
            .collect();
        let targets = Targets::new(&hashes);
        let hits = Mutex::new(Vec::new());
        let stop = AtomicBool::new(false);
        let progress = AtomicU64::new(0);
        let done = CpuScanner::new(threads).scan(&range, &targets, &stop, &progress, &|h| {
            hits.lock().unwrap().push(h)
        });
        assert!(done);
        assert_eq!(progress.load(Ordering::Relaxed) as u128, range.count);
        let mut v = hits.into_inner().unwrap();
        v.sort_by_key(|h| h.key);
        v
    }

    #[test]
    fn finds_keys_at_edges_and_inside() {
        let start = U256::from_hex("2238200000").unwrap();
        let count: u128 = 3 * GROUP as u128 + 17;
        let last = start.add_u128(count - 1).0;
        let inside = start.add_u128(GROUP as u128).0; // group boundary
        let keys = vec![start, inside, last];
        let hits = run(KeyRange { start, count }, &keys, 3);
        assert_eq!(hits.iter().map(|h| h.key).collect::<Vec<_>>(), keys);
        // just outside the range must not be reported
        let outside = start.add_u128(count).0;
        assert!(run(KeyRange { start, count }, &[outside], 2).is_empty());
    }

    #[test]
    fn small_keys_slow_path() {
        let start = U256::from_u128(1);
        let keys = vec![
            U256::from_u128(1),
            U256::from_u128(5),
            U256::from_u128(3000),
        ];
        let hits = run(KeyRange { start, count: 4000 }, &keys, 2);
        assert_eq!(hits.len(), 3);
    }

    #[test]
    fn puzzle38_known_key() {
        // Puzzle 38 (solved): key 22382facd0, address 1HBtApAFA9B2YZw3G2YKSMCtb3dVnjuNe2
        let h = decode_p2pkh("1HBtApAFA9B2YZw3G2YKSMCtb3dVnjuNe2").unwrap();
        let key = U256::from_hex("22382facd0").unwrap();
        assert_eq!(mul_g(&key).unwrap().hash160_compressed(), h);
    }
}
