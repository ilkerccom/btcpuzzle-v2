//! Live status panel.
//!
//! On a terminal, a framed panel stays at the bottom of the screen and is
//! redrawn twice a second; normal log lines scroll above it. Without a
//! terminal (Docker logs, a pipe) or with `--plain`, a one-line summary is
//! printed every 30 seconds instead.

use crate::log;
use std::collections::VecDeque;
use std::io::{IsTerminal, Write};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Mutex;
use std::time::{Duration, Instant};

// ---------------------------------------------------------------- terminal

/// Panel mode: stdout is a terminal that understands ANSI sequences.
static LIVE: AtomicBool = AtomicBool::new(false);
/// Colored output.
static COLOR: AtomicBool = AtomicBool::new(false);

/// What is on screen below the last log line.
struct Screen {
    /// Lines of the panel as drawn last (with color codes).
    lines: Vec<String>,
    /// Visible width of each drawn line.
    widths: Vec<usize>,
}

static SCREEN: Mutex<Screen> = Mutex::new(Screen {
    lines: Vec::new(),
    widths: Vec::new(),
});

/// Chooses the output style. Call once, before anything is printed.
pub fn init(plain: bool) {
    let tty = std::io::stdout().is_terminal();
    let vt = tty && !plain && enable_vt();
    LIVE.store(vt, Ordering::Relaxed);
    let no_color = std::env::var_os("NO_COLOR").is_some_and(|v| !v.is_empty());
    COLOR.store(vt && !no_color, Ordering::Relaxed);
}

pub fn live() -> bool {
    LIVE.load(Ordering::Relaxed)
}

#[cfg(windows)]
fn enable_vt() -> bool {
    use windows_sys::Win32::System::Console::{
        GetConsoleMode, GetStdHandle, SetConsoleMode, ENABLE_VIRTUAL_TERMINAL_PROCESSING,
        STD_OUTPUT_HANDLE,
    };
    // SAFETY: plain console API calls on the process's own stdout handle.
    unsafe {
        let h = GetStdHandle(STD_OUTPUT_HANDLE);
        let mut mode = 0u32;
        if GetConsoleMode(h, &mut mode) == 0 {
            return false;
        }
        mode & ENABLE_VIRTUAL_TERMINAL_PROCESSING != 0
            || SetConsoleMode(h, mode | ENABLE_VIRTUAL_TERMINAL_PROCESSING) != 0
    }
}

#[cfg(not(windows))]
fn enable_vt() -> bool {
    std::env::var("TERM").map(|t| t != "dumb").unwrap_or(false)
}

/// Terminal width in columns.
#[cfg(windows)]
fn term_cols() -> usize {
    use windows_sys::Win32::System::Console::{
        GetConsoleScreenBufferInfo, GetStdHandle, CONSOLE_SCREEN_BUFFER_INFO, STD_OUTPUT_HANDLE,
    };
    // SAFETY: the info struct is plain data and is only read on success.
    unsafe {
        let mut info: CONSOLE_SCREEN_BUFFER_INFO = std::mem::zeroed();
        if GetConsoleScreenBufferInfo(GetStdHandle(STD_OUTPUT_HANDLE), &mut info) != 0 {
            let w = info.srWindow.Right - info.srWindow.Left + 1;
            if w > 0 {
                return w as usize;
            }
        }
    }
    80
}

#[cfg(not(windows))]
fn term_cols() -> usize {
    // SAFETY: TIOCGWINSZ only fills the winsize struct.
    unsafe {
        let mut ws: libc::winsize = std::mem::zeroed();
        if libc::ioctl(libc::STDOUT_FILENO, libc::TIOCGWINSZ, &mut ws) == 0 && ws.ws_col > 0 {
            return ws.ws_col as usize;
        }
    }
    80
}

/// Rows the drawn panel takes now (lines wrap if the window got narrower).
fn drawn_rows(sc: &Screen, cols: usize) -> usize {
    sc.widths
        .iter()
        .map(|w| (*w).max(1).div_ceil(cols.max(1)))
        .sum()
}

/// Escape sequence that moves up over the panel and clears it.
fn erase(sc: &Screen, cols: usize) -> String {
    match drawn_rows(sc, cols) {
        0 => String::new(),
        n => format!("\r\x1b[{n}A\x1b[J"),
    }
}

/// Prints a log line above the panel (or just prints it).
pub fn print_line(line: &str, to_stderr: bool) {
    let sc = SCREEN.lock().unwrap_or_else(|e| e.into_inner());
    if sc.lines.is_empty() {
        if to_stderr {
            eprintln!("{line}");
        } else {
            println!("{line}");
        }
        return;
    }
    let cols = term_cols();
    let mut out = std::io::stdout().lock();
    let _ = out.write_all(erase(&sc, cols).as_bytes());
    if to_stderr {
        let _ = out.flush();
        eprintln!("{line}");
    } else {
        let _ = writeln!(out, "{line}");
    }
    let mut redraw = String::new();
    for l in &sc.lines {
        redraw.push_str(l);
        redraw.push('\n');
    }
    let _ = out.write_all(redraw.as_bytes());
    let _ = out.flush();
}

/// Replaces the panel with `lines`.
fn draw(lines: Vec<String>) {
    let mut sc = SCREEN.lock().unwrap_or_else(|e| e.into_inner());
    let cols = term_cols();
    let mut buf = erase(&sc, cols);
    for l in &lines {
        buf.push_str(l);
        buf.push('\n');
    }
    let mut out = std::io::stdout().lock();
    let _ = out.write_all(buf.as_bytes());
    let _ = out.flush();
    sc.widths = lines.iter().map(|l| vis_len(l)).collect();
    sc.lines = lines;
}

/// Leaves the panel on screen as it is; later lines print below it.
fn detach() {
    let mut sc = SCREEN.lock().unwrap_or_else(|e| e.into_inner());
    sc.lines.clear();
    sc.widths.clear();
}

// ------------------------------------------------------------------ styling

pub const DIM: &str = "2";
pub const BOLD: &str = "1";
pub const RED: &str = "31";
pub const GREEN: &str = "32";
pub const YELLOW: &str = "33";
pub const CYAN: &str = "36";
pub const BRIGHT_GREEN: &str = "1;92";

/// `text` in the given SGR style, when colors are on.
pub fn paint(style: &str, text: &str) -> String {
    if COLOR.load(Ordering::Relaxed) && !text.is_empty() {
        format!("\x1b[{style}m{text}\x1b[0m")
    } else {
        text.to_string()
    }
}

/// Visible length (characters outside escape sequences).
fn vis_len(s: &str) -> usize {
    let mut n = 0;
    let mut esc = false;
    for c in s.chars() {
        if esc {
            esc = c != 'm';
        } else if c == '\x1b' {
            esc = true;
        } else {
            n += 1;
        }
    }
    n
}

/// `s` cut or padded to exactly `w` visible characters.
fn fit(s: &str, w: usize) -> String {
    let mut out = String::new();
    let mut n = 0;
    let mut esc = false;
    let mut cut = false;
    for c in s.chars() {
        if esc {
            out.push(c);
            esc = c != 'm';
            continue;
        }
        if c == '\x1b' {
            out.push(c);
            esc = true;
            continue;
        }
        if n == w {
            cut = true;
            break;
        }
        out.push(c);
        n += 1;
    }
    if cut && COLOR.load(Ordering::Relaxed) {
        out.push_str("\x1b[0m");
    }
    out.extend(std::iter::repeat_n(' ', w - n));
    out
}

const SPARKS: [char; 8] = ['▁', '▂', '▃', '▄', '▅', '▆', '▇', '█'];

/// A sparkline of the last `w` values, scaled to the largest one.
fn sparkline(values: &VecDeque<f64>, w: usize) -> String {
    let take = values.len().min(w);
    let vals: Vec<f64> = values.iter().skip(values.len() - take).copied().collect();
    let max = vals.iter().cloned().fold(0.0, f64::max);
    let mut s: String = std::iter::repeat_n(' ', w - take).collect();
    for v in vals {
        let i = if max > 0.0 {
            ((v / max) * 7.0).round().clamp(0.0, 7.0) as usize
        } else {
            0
        };
        s.push(SPARKS[i]);
    }
    s
}

/// A progress bar `w` characters wide, with eighth-block precision.
fn bar(frac: f64, w: usize) -> String {
    const PART: [char; 8] = [' ', '▏', '▎', '▍', '▌', '▋', '▊', '▉'];
    let cells = frac.clamp(0.0, 1.0) * w as f64;
    let full = cells.floor() as usize;
    let mut done: String = std::iter::repeat_n('█', full).collect();
    let mut rest = w - full;
    if rest > 0 {
        let p = ((cells - full as f64) * 8.0).floor() as usize;
        if p > 0 {
            done.push(PART[p]);
            rest -= 1;
        }
    }
    let todo: String = std::iter::repeat_n('░', rest).collect();
    format!("{}{}", paint(GREEN, &done), paint(DIM, &todo))
}

// -------------------------------------------------------------------- board

/// What a worker is doing right now.
pub struct Work {
    /// Range HEX (masked if needed) or job id.
    pub job: String,
    /// 0..1 for range mode; `None` when there is no end (kangaroo).
    pub progress: Option<f64>,
    pub speed: f64,
    /// Seconds left.
    pub eta: Option<f64>,
    /// Keys (or steps) done in this job so far.
    pub done: f64,
    pub elapsed: f64,
    /// Mode-specific details (proofs, DPs).
    pub detail: String,
}

struct Slot {
    label: String,
    device: String,
    work: Option<Work>,
    /// Shown while not working.
    status: String,
}

struct State {
    puzzle: u32,
    /// Extra text after the puzzle number (reward); cleared if the puzzle changes.
    note: String,
    target: String,
    slots: Vec<Slot>,
    /// Total speed, one sample per second.
    history: VecDeque<f64>,
    peak: f64,
    /// Keys (steps) of jobs that ended.
    committed: f64,
    jobs: u64,
    found: u32,
}

pub struct Board {
    state: Mutex<State>,
    start: Instant,
    kangaroo: bool,
    worker: String,
}

const HISTORY: usize = 120;
const MAX_WIDTH: usize = 100;
const PLAIN_EVERY: Duration = Duration::from_secs(30);

impl Board {
    /// `devices`: (label, device name) for each worker slot.
    pub fn new(
        puzzle: u32,
        note: String,
        target: String,
        worker: &str,
        kangaroo: bool,
        devices: Vec<(String, String)>,
    ) -> Board {
        Board {
            state: Mutex::new(State {
                puzzle,
                note,
                target,
                slots: devices
                    .into_iter()
                    .map(|(label, device)| Slot {
                        label,
                        device,
                        work: None,
                        status: "starting".into(),
                    })
                    .collect(),
                history: VecDeque::new(),
                peak: 0.0,
                committed: 0.0,
                jobs: 0,
                found: 0,
            }),
            start: Instant::now(),
            kangaroo,
            worker: worker.to_string(),
        }
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }

    pub fn work(&self, slot: usize, w: Work) {
        self.lock().slots[slot].work = Some(w);
    }

    /// The worker is not scanning: show what it is doing instead.
    pub fn status(&self, slot: usize, msg: impl Into<String>) {
        let mut s = self.lock();
        let msg = msg.into();
        let sl = &mut s.slots[slot];
        sl.status = msg;
        if let Some(w) = sl.work.take() {
            s.committed += w.done;
        }
    }

    /// The current job ended; `completed` counts it as a finished job.
    pub fn finish(&self, slot: usize, completed: bool, msg: impl Into<String>) {
        self.status(slot, msg);
        if completed {
            self.lock().jobs += 1;
        }
    }

    pub fn set_target(&self, puzzle: u32, target: &str) {
        let mut s = self.lock();
        if s.puzzle != puzzle {
            s.puzzle = puzzle;
            s.note.clear();
        }
        s.target = target.to_string();
    }

    pub fn target_found(&self) {
        self.lock().found += 1;
    }

    fn unit(&self) -> &'static str {
        if self.kangaroo {
            "step"
        } else {
            "key"
        }
    }

    fn speed(&self, v: f64) -> String {
        log::format_rate(v, self.unit())
    }

    fn render(&self, s: &State, cols: usize) -> Vec<String> {
        let width = cols.saturating_sub(1).clamp(44, MAX_WIDTH);
        let inner = width - 4;
        let border = |t: &str| paint(DIM, t);
        let row =
            |content: &str| format!("{} {} {}", border("│"), fit(content, inner), border("│"));
        let rule = || border(&format!("├{}┤", "─".repeat(width - 2)));
        let uptime = self.start.elapsed().as_secs_f64();
        let label = |t: &str| paint(DIM, &format!("{t:<8}"));

        let mut out = Vec::new();
        // ╭─ btcpuzzle.info v2 ───── uptime 00:01:02 ─╮
        let title = format!(" btcpuzzle.info v{} ", env!("CARGO_PKG_VERSION"));
        let mut up = format!(" uptime {} ", log::format_duration(uptime));
        let mut title = title;
        if title.chars().count() + up.chars().count() > width - 4 {
            up = format!(" {} ", log::format_duration(uptime));
        }
        if title.chars().count() + up.chars().count() > width - 4 {
            title = " btcpuzzle.info ".into();
        }
        let fill = (width - 4).saturating_sub(title.chars().count() + up.chars().count());
        out.push(format!(
            "{}{}{}{}{}",
            border("╭─"),
            paint(&format!("{BOLD};{CYAN}"), &title),
            border(&"─".repeat(fill)),
            paint(DIM, &up),
            border("─╮")
        ));

        let mode = if self.kangaroo {
            "kangaroo (shared pool)"
        } else {
            "range"
        };
        let dot = || paint(DIM, "·");
        let mut puzzle = vec![paint(BOLD, &format!("#{}", s.puzzle))];
        if !s.note.is_empty() {
            puzzle.push(paint(YELLOW, &s.note));
        }
        puzzle.push(mode.to_string());
        puzzle.push(format!("worker {}", paint(BOLD, &self.worker)));
        out.push(row(&format!(
            "{}{}",
            label("Puzzle"),
            puzzle.join(&format!(" {} ", dot()))
        )));
        if !s.target.is_empty() {
            out.push(row(&format!("{}{}", label("Target"), s.target)));
        }

        // Speed line with sparkline.
        let total: f64 = s
            .slots
            .iter()
            .filter_map(|x| x.work.as_ref().map(|w| w.speed))
            .sum();
        let done_now: f64 = s
            .slots
            .iter()
            .filter_map(|x| x.work.as_ref().map(|w| w.done))
            .sum();
        let session = s.committed + done_now;
        let avg = session / uptime.max(1.0);
        let head = format!(
            "{}{}",
            label("Speed"),
            paint(BRIGHT_GREEN, &format!("{:<14}", self.speed(total)))
        );
        let tail = format!(
            "  avg {} {} peak {}",
            self.speed(avg),
            paint(DIM, "·"),
            self.speed(s.peak)
        );
        let spark_w = inner
            .saturating_sub(vis_len(&head) + vis_len(&tail))
            .min(HISTORY);
        out.push(row(&format!(
            "{head}{}{tail}",
            paint(CYAN, &sparkline(&s.history, spark_w))
        )));

        // Workers.
        out.push(rule());
        let two_lines = s.slots.len() <= 4;
        let lw = s
            .slots
            .iter()
            .map(|x| x.label.len())
            .max()
            .unwrap_or(0)
            .max(3)
            + 1;
        for sl in &s.slots {
            let lab = paint(BOLD, &format!("{:<lw$}", sl.label));
            match &sl.work {
                Some(w) => {
                    let speed = format!("{:>13}", self.speed(w.speed));
                    let job = format!("{:<10}", w.job);
                    let line = match w.progress {
                        Some(p) => {
                            let eta = format!(
                                "ETA {}",
                                w.eta.map_or("--:--:--".into(), log::format_duration)
                            );
                            let pct = format!("{:>7.2}%", p * 100.0);
                            let fixed = lw
                                + job.chars().count()
                                + 2
                                + pct.len()
                                + speed.len()
                                + 2
                                + eta.len()
                                + 1;
                            let bw = inner.saturating_sub(fixed).max(5);
                            format!(
                                "{lab}{job}  {}{} {}  {}",
                                bar(p, bw),
                                paint(BOLD, &pct),
                                paint(GREEN, &speed),
                                paint(YELLOW, &eta)
                            )
                        }
                        None => {
                            let el = log::format_duration(w.elapsed);
                            let fixed = lw + job.chars().count() + 2 + speed.len() + 2 + el.len();
                            format!(
                                "{lab}{job}  {}{}  {}",
                                fit(&w.detail, inner.saturating_sub(fixed)),
                                paint(GREEN, &speed),
                                paint(DIM, &el)
                            )
                        }
                    };
                    out.push(row(&line));
                    if two_lines {
                        let mut sub = vec![sl.device.clone()];
                        if w.progress.is_some() {
                            if !w.detail.is_empty() {
                                sub.push(w.detail.clone());
                            }
                            sub.push(format!("elapsed {}", log::format_duration(w.elapsed)));
                        }
                        out.push(row(&format!("{:lw$}{}", "", paint(DIM, &sub.join(" · ")))));
                    }
                }
                None => {
                    out.push(row(&format!(
                        "{lab}{}",
                        paint(YELLOW, &format!("{}...", sl.status))
                    )));
                    if two_lines {
                        out.push(row(&format!("{:lw$}{}", "", paint(DIM, &sl.device))));
                    }
                }
            }
        }

        // Session totals.
        out.push(rule());
        let mut parts = vec![if self.kangaroo {
            format!("{} steps", log::format_count(session))
        } else {
            format!(
                "{} {} scanned {} {} keys",
                s.jobs,
                if s.jobs == 1 { "range" } else { "ranges" },
                paint(DIM, "·"),
                log::format_count(session)
            )
        }];
        if !self.kangaroo {
            parts.push(if s.found > 0 {
                paint(
                    &format!("{BOLD};{GREEN}"),
                    &format!("TARGET FOUND x{}", s.found),
                )
            } else {
                "target not found yet".into()
            });
        }
        out.push(row(&format!(
            "{}{}",
            label("Session"),
            parts.join(&format!(" {} ", paint(DIM, "·")))
        )));
        out.push(border(&format!("╰{}╯", "─".repeat(width - 2))));
        out
    }

    /// One line for logs without a terminal.
    fn render_plain(&self, s: &State) -> String {
        let total: f64 = s
            .slots
            .iter()
            .filter_map(|x| x.work.as_ref().map(|w| w.speed))
            .sum();
        let mut parts = vec![format!("Status: {}", self.speed(total))];
        for sl in &s.slots {
            let name = if sl.label.is_empty() { "" } else { &sl.label };
            parts.push(match &sl.work {
                Some(w) => match w.progress {
                    Some(p) => format!(
                        "{name} {} {:.2}% ETA {}",
                        w.job,
                        p * 100.0,
                        w.eta.map_or("--:--:--".into(), log::format_duration)
                    ),
                    None => format!("{name} {} {}", w.job, w.detail),
                },
                None => format!("{name} {}", sl.status),
            });
        }
        if !self.kangaroo {
            parts.push(format!("{} ranges scanned", s.jobs));
        }
        parts.push(format!(
            "uptime {}",
            log::format_duration(self.start.elapsed().as_secs_f64())
        ));
        parts.join(" | ")
    }

    /// Redraws the panel until `done` is set, then leaves it on screen.
    pub fn run(&self, done: &AtomicBool) {
        let mut last_sample = Instant::now();
        let mut last_plain = Instant::now();
        while !done.load(Ordering::Relaxed) {
            {
                let mut s = self.lock();
                if last_sample.elapsed() >= Duration::from_secs(1) {
                    last_sample = Instant::now();
                    let total: f64 = s
                        .slots
                        .iter()
                        .filter_map(|x| x.work.as_ref().map(|w| w.speed))
                        .sum();
                    s.history.push_back(total);
                    if s.history.len() > HISTORY {
                        s.history.pop_front();
                    }
                    s.peak = s.peak.max(total);
                }
                if live() {
                    let lines = self.render(&s, term_cols());
                    drop(s);
                    draw(lines);
                } else if last_plain.elapsed() >= PLAIN_EVERY {
                    last_plain = Instant::now();
                    let line = self.render_plain(&s);
                    drop(s);
                    log::console(&line);
                }
            }
            std::thread::sleep(Duration::from_millis(500));
        }
        if live() {
            let lines = self.render(&self.lock(), term_cols());
            draw(lines);
            detach();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fit_and_measure() {
        assert_eq!(vis_len("\x1b[32mabc\x1b[0m"), 3);
        assert_eq!(fit("abcdef", 3), "abc");
        assert_eq!(fit("ab", 4), "ab  ");
        assert_eq!(vis_len(&fit("\x1b[1mabcdef\x1b[0m", 4)), 4);
    }

    #[test]
    fn bar_width() {
        for f in [0.0, 0.013, 0.5, 0.999, 1.0] {
            assert_eq!(vis_len(&bar(f, 20)), 20);
        }
    }

    #[test]
    fn panel_lines_fit_the_window() {
        let b = Board::new(
            71,
            "reward 7.1 BTC".into(),
            "1PWo3JeB9jrGwfHDNpdGK54CRas7fsVzXU".into(),
            "rig1",
            false,
            vec![
                ("g0".into(), "NVIDIA GeForce RTX 3090 (CUDA)".into()),
                ("g1".into(), "x".into()),
            ],
        );
        b.work(
            0,
            Work {
                job: "3AB8443".into(),
                progress: Some(0.42),
                speed: 2.0e9,
                eta: Some(300.0),
                done: 1e12,
                elapsed: 100.0,
                detail: "proofs 3/6".into(),
            },
        );
        for cols in [45, 80, 120, 200] {
            let s = b.lock();
            let lines = b.render(&s, cols);
            let w = lines.iter().map(|l| vis_len(l)).collect::<Vec<_>>();
            assert!(w.iter().all(|x| *x == w[0] && *x < cols), "{cols}: {w:?}");
        }
    }
}
