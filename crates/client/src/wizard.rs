//! First-run setup: asks for the essentials and writes `pool.conf`.

use crate::api::{Api, PuzzleInfo};
use crate::config::{Config, DEFAULT_API_URL};
use std::io::{self, BufRead, Write};
use std::path::Path;

fn ask(prompt: &str, default: &str) -> io::Result<String> {
    if default.is_empty() {
        print!("{prompt}: ");
    } else {
        print!("{prompt} [{default}]: ");
    }
    io::stdout().flush()?;
    let mut line = String::new();
    if io::stdin().lock().read_line(&mut line)? == 0 {
        return Err(io::Error::new(io::ErrorKind::UnexpectedEof, "no input"));
    }
    let v = line.trim();
    Ok(if v.is_empty() {
        default.to_string()
    } else {
        v.to_string()
    })
}

/// The puzzle list as the wizard shows it: solved puzzles left out (the old
/// API still lists some of them as available), and so are puzzles that are on
/// the pool but not active yet (marked "next" on the site), the real puzzles by number,
/// the test pool last. The suggested puzzle is the pool's default one, else
/// the first real puzzle.
fn puzzle_menu(list: Vec<PuzzleInfo>) -> (Vec<PuzzleInfo>, Option<u32>) {
    let mut list: Vec<PuzzleInfo> = list
        .into_iter()
        .filter(|p| p.is_test_pool || (!p.is_completed && p.is_active))
        .collect();
    list.sort_by_key(|p| (p.is_test_pool, p.code));
    let default = list
        .iter()
        .find(|p| p.is_default && !p.is_test_pool)
        .or_else(|| list.iter().find(|p| !p.is_test_pool))
        .map(|p| p.code);
    (list, default)
}

pub fn run(path: &Path) -> Result<Config, String> {
    let e = |err: io::Error| format!("setup cancelled: {}", btcpuzzle_core::errtext::io(&err));
    println!();
    println!(
        "Welcome to the btcpuzzle.info client! No configuration was found, so let's create one."
    );
    println!("You can change everything later in {}.\n", path.display());

    let mut cfg = Config::default();
    loop {
        let prompt =
            "Miner token (from your btcpuzzle.info dashboard; hidden while you type or paste): ";
        use std::io::IsTerminal;
        let t = if io::stdin().is_terminal() {
            rpassword::prompt_password(prompt)
                .map_err(e)?
                .trim()
                .to_string()
        } else {
            // Piped input (scripts): read it the plain way.
            ask("Miner token", "").map_err(e)?
        };
        if !t.is_empty() {
            cfg.user_token = t;
            break;
        }
        println!("  The token is required.");
    }

    let api = Api::new(DEFAULT_API_URL, "", "");
    let mut default_puzzle = "71".to_string();
    match api.available_puzzles().map(puzzle_menu) {
        Ok((list, default)) if !list.is_empty() => {
            println!("\nPuzzles you can work on:");
            for p in &list {
                let mut tags = Vec::new();
                if p.is_test_pool {
                    tags.push("test pool".to_string());
                } else if p.reward > 0.0 {
                    tags.push(format!("reward {} BTC", p.reward));
                }
                if p.search_mode.as_deref() == Some("kangaroo") {
                    tags.push("kangaroo".into());
                }
                if Some(p.code) == default {
                    tags.push("default".into());
                }
                let tag = if tags.is_empty() {
                    String::new()
                } else {
                    format!(" ({})", tags.join(", "))
                };
                println!("  {:>4}  {}{tag}", p.code, p.name);
            }
            if let Some(code) = default {
                default_puzzle = code.to_string();
            }
        }
        _ => println!("\n(Could not load the puzzle list; enter the number yourself.)"),
    }
    loop {
        let v = ask("\nPuzzle number", &default_puzzle).map_err(e)?;
        match v.parse::<u32>() {
            Ok(n) if (1..=160).contains(&n) => {
                cfg.target_puzzle = n;
                break;
            }
            _ => println!("  Enter a number from 1 to 160."),
        }
    }
    cfg.worker_name = ask("Worker name (letters and digits, empty = random)", "").map_err(e)?;

    cfg.write_file(path)?;
    println!("\nSaved {}. Optional settings (Telegram, webhook, RSA encryption) are explained in that file.\n", path.display());
    Ok(cfg)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The live (v1) API's answer: solved 66-69 still listed, the test pool first.
    #[test]
    fn menu_hides_solved_puzzles_suggests_the_default_and_puts_the_test_pool_last() {
        let json = r#"[
            {"code":38,"name":"Puzzle 38","isTestPool":true,"isCompleted":true,"reward":0},
            {"code":66,"name":"Puzzle 66","isCompleted":true,"reward":6.6},
            {"code":69,"name":"Puzzle 69","isCompleted":true,"reward":6.9},
            {"code":73,"name":"Puzzle 73","reward":7.3},
            {"code":71,"name":"Puzzle 71","isDefault":true,"reward":7.1},
            {"code":72,"name":"Puzzle 72","reward":7.2}
        ]"#;
        let list: Vec<PuzzleInfo> = serde_json::from_str(json).unwrap();
        let (menu, default) = puzzle_menu(list);
        assert_eq!(
            menu.iter().map(|p| p.code).collect::<Vec<_>>(),
            [71, 72, 73, 38]
        );
        assert_eq!(default, Some(71));

        // Puzzles marked "next" are on the pool list but not active: hidden.
        let json = r#"[
            {"code":71,"isDefault":true,"isActive":true},
            {"code":72,"isNextPuzzle":true,"isActive":false},
            {"code":73,"isNextPuzzle":true,"isActive":false},
            {"code":140,"searchMode":"kangaroo","isActive":true},
            {"code":38,"isTestPool":true,"isActive":true}
        ]"#;
        let list: Vec<PuzzleInfo> = serde_json::from_str(json).unwrap();
        assert_eq!(
            puzzle_menu(list)
                .0
                .iter()
                .map(|p| p.code)
                .collect::<Vec<_>>(),
            [71, 140, 38]
        );

        // No default flag (older servers): the first real puzzle.
        let list: Vec<PuzzleInfo> =
            serde_json::from_str(r#"[{"code":38,"isTestPool":true},{"code":74},{"code":72}]"#)
                .unwrap();
        assert_eq!(puzzle_menu(list).1, Some(72));
    }
}
