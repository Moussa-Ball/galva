//! Locating the standard library on disk.
//!
//! One implementation, shared by the checker and both engines — the search
//! used to live in three copies, which is how a program outside the source
//! tree could be told there is no standard library anywhere (SPEC §15,
//! ADR 0019).

use std::path::{Path, PathBuf};

/// Find the standard library directory for a program whose importing file
/// sits in `base_dir`. The search order is the contract of SPEC §15:
///
/// 1. `GALVA_STD`, when it names a real directory — explicit intent wins.
/// 2. Walking up from the importing file — a project's own `std/` always
///    wins over the installation's, so a checkout can develop the library
///    against its own programs.
/// 3. `<executable>/../share/galva/std` — the installed layout.
/// 4. Walking up from the executable's own directory — development builds
///    (`target/debug/galva` finds the repository's `std/`) and side-by-side
///    layouts where the library simply sits next to the binary.
pub fn find_std_dir(base_dir: &Path) -> Option<PathBuf> {
    if let Some(explicit) = std::env::var_os("GALVA_STD") {
        let candidate = PathBuf::from(explicit);
        if candidate.is_dir() {
            return Some(candidate);
        }
    }
    if let Some(found) = walk_up(base_dir) {
        return Some(found);
    }
    let exe = std::env::current_exe().ok()?;
    let dir = exe.parent()?;
    let installed = dir.join("..").join("share").join("galva").join("std");
    if installed.is_dir() {
        return Some(installed);
    }
    walk_up(dir)
}

fn walk_up(start: &Path) -> Option<PathBuf> {
    let mut dir = start.to_path_buf();
    loop {
        let candidate = dir.join("std");
        if candidate.is_dir() {
            return Some(candidate);
        }
        if !dir.pop() {
            return None;
        }
    }
}

/// Resolve `use galva.<tail>` to a file inside the standard library
/// directory — `<std>/<tail>.gva`, or `<std>/<tail>/mod.gva` for a module
/// with children. One program has one standard library: the first directory
/// the search finds, never a mix of modules from several.
pub fn resolve_std_module(base_dir: &Path, tail: &str) -> Option<PathBuf> {
    let std = find_std_dir(base_dir)?;
    [
        std.join(format!("{tail}.gva")),
        std.join(tail).join("mod.gva"),
    ]
    .into_iter()
    .find(|candidate| candidate.is_file())
}
