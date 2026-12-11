//! Byte-pair encoding — the trainable tokenizer of ADR 0013. Training is
//! honest arithmetic: start from the character vocabulary, count adjacent
//! pairs, merge the most frequent, repeat until the vocabulary is full.
//! Encoding applies the merges in training order; decoding concatenates the
//! pieces back byte for byte.

use std::collections::HashMap;

/// A trained tokenizer: the pieces (id → text) and the merge table in
/// training order (pair → rank, lower rank = earlier merge = higher priority).
pub struct Tokenizer {
    pub pieces: Vec<String>,
    /// (left, right) piece ids → (merged id, rank). Rank is the merge order.
    pub merges: HashMap<(u32, u32), (u32, u32)>,
    /// character → piece id, for the first encoding step.
    char_ids: HashMap<char, u32>,
}

impl Tokenizer {
    /// Train on a corpus: characters first, then repeated merges of the most
    /// frequent adjacent pair until `vocab` pieces exist. Deterministic —
    /// ties break on the pair's first occurrence order in the corpus.
    ///
    /// The training loop is incremental: the corpus lives in a doubly-linked
    /// chain, each pair kind knows the positions where it starts, and a merge
    /// only updates the junctions it touches — so training on a real corpus
    /// costs what the corpus costs once, not once per merge.
    pub fn train(corpus: &str, vocab: usize) -> Result<Tokenizer, String> {
        let mut pieces: Vec<String> = Vec::new();
        let mut char_ids: HashMap<char, u32> = HashMap::new();
        // Stable character order: first occurrence, so the same corpus always
        // yields the same vocabulary.
        for ch in corpus.chars() {
            if let std::collections::hash_map::Entry::Vacant(entry) = char_ids.entry(ch) {
                entry.insert(pieces.len() as u32);
                pieces.push(ch.to_string());
            }
        }
        if pieces.len() >= vocab {
            return Err(format!(
                "the corpus already has {} distinct characters — `vocab` must be larger than that",
                pieces.len()
            ));
        }

        // The chain: piece id per position, dead positions marked DEAD.
        const DEAD: u32 = u32::MAX;
        const NONE: i64 = -1;
        let n = corpus.chars().count();
        let mut piece_at: Vec<u32> = corpus.chars().map(|c| char_ids[&c]).collect();
        let mut prev: Vec<i64> = (0..n as i64).map(|i| i - 1).collect();
        let mut next: Vec<i64> = (0..n as i64).map(|i| i + 1).collect();
        if n > 0 {
            next[n - 1] = NONE;
        }
        // counts: pair -> total live occurrences; positions: pair -> ordered
        // start positions (order is the deterministic tie-break).
        let mut counts: HashMap<(u32, u32), usize> = HashMap::new();
        let mut positions: HashMap<(u32, u32), std::collections::BTreeSet<usize>> = HashMap::new();
        for i in 0..n.saturating_sub(1) {
            let pair = (piece_at[i], piece_at[i + 1]);
            *counts.entry(pair).or_insert(0) += 1;
            positions.entry(pair).or_default().insert(i);
        }

        /// Remove one occurrence of the pair starting at `at`, if alive.
        fn uncount(
            piece_at: &[u32],
            next: &[i64],
            counts: &mut HashMap<(u32, u32), usize>,
            positions: &mut HashMap<(u32, u32), std::collections::BTreeSet<usize>>,
            at: usize,
        ) {
            if piece_at[at] == DEAD {
                return;
            }
            let nxt = next[at];
            if nxt < 0 || piece_at[nxt as usize] == DEAD {
                return;
            }
            let pair = (piece_at[at], piece_at[nxt as usize]);
            if let Some(c) = counts.get_mut(&pair) {
                *c = c.saturating_sub(1);
            }
            if let Some(set) = positions.get_mut(&pair) {
                set.remove(&at);
            }
        }
        /// Add one occurrence of the pair starting at `at`, if alive.
        fn recount(
            piece_at: &[u32],
            next: &[i64],
            counts: &mut HashMap<(u32, u32), usize>,
            positions: &mut HashMap<(u32, u32), std::collections::BTreeSet<usize>>,
            at: usize,
        ) {
            if piece_at[at] == DEAD {
                return;
            }
            let nxt = next[at];
            if nxt < 0 || piece_at[nxt as usize] == DEAD {
                return;
            }
            let pair = (piece_at[at], piece_at[nxt as usize]);
            *counts.entry(pair).or_insert(0) += 1;
            positions.entry(pair).or_default().insert(at);
        }

        let mut merges: HashMap<(u32, u32), (u32, u32)> = HashMap::new();
        while pieces.len() < vocab {
            // Most frequent pair; ties break on earliest first position —
            // deterministic, same corpus, same merges.
            let mut best: Option<((u32, u32), usize, usize)> = None;
            for (&pair, &count) in counts.iter() {
                if count < 2 {
                    continue;
                }
                let first = positions
                    .get(&pair)
                    .and_then(|s| s.iter().next().copied())
                    .unwrap_or(usize::MAX);
                let better = match best {
                    None => true,
                    Some((_, bcount, bfirst)) => {
                        count > bcount || (count == bcount && first < bfirst)
                    }
                };
                if better {
                    best = Some((pair, count, first));
                }
            }
            let Some(((left, right), _, _)) = best else {
                break;
            };
            let merged = pieces.len() as u32;
            pieces.push(format!(
                "{}{}",
                pieces[left as usize], pieces[right as usize]
            ));
            let rank = merges.len() as u32;
            merges.insert((left, right), (merged, rank));

            // Splice every live occurrence — the positions set is the exact
            // list, stale entries skipped lazily.
            let targets: Vec<usize> = positions
                .get(&(left, right))
                .map(|s| s.iter().copied().collect())
                .unwrap_or_default();
            for at in targets {
                if piece_at[at] != left {
                    continue; // consumed by an overlapping merge this round
                }
                let second = next[at];
                if second < 0 || piece_at[second as usize] != right {
                    continue;
                }
                let second = second as usize;
                let before = prev[at];
                let after = next[second];
                // Uncount the three junctions the splice touches.
                if before >= 0 {
                    uncount(
                        &piece_at,
                        &next,
                        &mut counts,
                        &mut positions,
                        before as usize,
                    );
                }
                uncount(&piece_at, &next, &mut counts, &mut positions, at);
                uncount(&piece_at, &next, &mut counts, &mut positions, second);
                // Splice: `at` becomes the merged piece, `second` dies.
                piece_at[at] = merged;
                piece_at[second] = DEAD;
                next[at] = after;
                if after >= 0 {
                    prev[after as usize] = at as i64;
                }
                // Recount the new junctions.
                if before >= 0 {
                    recount(
                        &piece_at,
                        &next,
                        &mut counts,
                        &mut positions,
                        before as usize,
                    );
                }
                recount(&piece_at, &next, &mut counts, &mut positions, at);
            }
        }
        Ok(Tokenizer {
            pieces,
            merges,
            char_ids,
        })
    }

    /// Encode text into piece ids: characters first, then the merges in
    /// training order — the deterministic BPE rule. An unseen character is an
    /// error naming it, never a silent substitution.
    ///
    /// Merges apply through a linked chain and a priority queue keyed by rank:
    /// each merge is local, so a whole corpus costs what it costs once, not
    /// once per merge — the naive rescan is the reference in the tests.
    pub fn encode(&self, text: &str) -> Result<Vec<u32>, String> {
        const DEAD: u32 = u32::MAX;
        const NONE: i64 = -1;
        let n = text.chars().count();
        let mut piece_at: Vec<u32> = Vec::with_capacity(n);
        for ch in text.chars() {
            match self.char_ids.get(&ch) {
                Some(id) => piece_at.push(*id),
                None => {
                    return Err(format!(
                        "the character `{ch}` was never seen in training — the tokenizer cannot encode it"
                    ));
                }
            }
        }
        if n == 0 {
            return Ok(Vec::new());
        }
        let mut prev: Vec<i64> = (0..n as i64).map(|i| i - 1).collect();
        let mut next: Vec<i64> = (0..n as i64).map(|i| i + 1).collect();
        next[n - 1] = NONE;

        // The queue: (rank, position) of every mergeable pair — stale entries
        // are skipped lazily when popped.
        let mut queue: std::collections::BinaryHeap<std::cmp::Reverse<(u32, usize)>> =
            std::collections::BinaryHeap::new();
        let pair_at = |piece_at: &[u32], next: &[i64], at: usize| -> Option<(u32, u32)> {
            if piece_at[at] == DEAD {
                return None;
            }
            let nxt = next[at];
            if nxt < 0 || piece_at[nxt as usize] == DEAD {
                return None;
            }
            Some((piece_at[at], piece_at[nxt as usize]))
        };
        for at in 0..n.saturating_sub(1) {
            if let Some(pair) = pair_at(&piece_at, &next, at)
                && let Some(&(_, rank)) = self.merges.get(&pair)
            {
                queue.push(std::cmp::Reverse((rank, at)));
            }
        }
        while let Some(std::cmp::Reverse((rank, at))) = queue.pop() {
            let Some(pair) = pair_at(&piece_at, &next, at) else {
                continue; // consumed by an earlier merge
            };
            let Some(&(merged, expected_rank)) = self.merges.get(&pair) else {
                continue;
            };
            if expected_rank != rank {
                continue; // stale: the pair changed under this entry
            }
            let second = next[at] as usize;
            let before = prev[at];
            let after = next[second];
            piece_at[at] = merged;
            piece_at[second] = DEAD;
            next[at] = after;
            if after >= 0 {
                prev[after as usize] = at as i64;
            }
            // The new junctions may themselves be mergeable.
            for junction in [before, at as i64] {
                if junction >= 0
                    && let Some(pair) = pair_at(&piece_at, &next, junction as usize)
                    && let Some(&(_, rank)) = self.merges.get(&pair)
                {
                    queue.push(std::cmp::Reverse((rank, junction as usize)));
                }
            }
        }
        // Positions in the array are in text order — scan once, skip the dead.
        Ok(piece_at.into_iter().filter(|p| *p != DEAD).collect())
    }

    /// Decode ids back to text — concatenating the pieces reproduces the
    /// input byte for byte.
    pub fn decode(&self, ids: &[u32]) -> Result<String, String> {
        let mut out = String::new();
        for id in ids {
            match self.pieces.get(*id as usize) {
                Some(piece) => out.push_str(piece),
                None => {
                    return Err(format!(
                        "id {id} is outside the vocabulary of {} pieces",
                        self.pieces.len()
                    ));
                }
            }
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roundtrip_is_exact() {
        let corpus = "to be or not to be, that is the question";
        let tok = Tokenizer::train(corpus, 40).unwrap();
        let ids = tok.encode("to be or not").unwrap();
        assert_eq!(tok.decode(&ids).unwrap(), "to be or not");
    }

    #[test]
    fn training_is_deterministic() {
        let corpus = "abababab cd cd ab";
        let a = Tokenizer::train(corpus, 25).unwrap();
        let b = Tokenizer::train(corpus, 25).unwrap();
        assert_eq!(a.pieces, b.pieces);
    }

    #[test]
    fn frequent_pairs_merge_first() {
        let corpus = "the the the the cat";
        let tok = Tokenizer::train(corpus, 25).unwrap();
        // "the" dominates the corpus — its pieces must merge early.
        assert!(tok.pieces.iter().any(|p| p == "th" || p == "the"));
    }

    /// The reference encoder: rescan the whole sequence for the lowest-rank
    /// pair every time — quadratic, obviously correct. The fast encoder must
    /// produce identical output on every input.
    fn encode_naive(tok: &Tokenizer, text: &str) -> Vec<u32> {
        let mut ids: Vec<u32> = text.chars().map(|c| tok.char_ids[&c]).collect();
        loop {
            let mut best: Option<(u32, usize)> = None;
            for (at, pair) in ids.windows(2).enumerate() {
                if let Some(&(_, rank)) = tok.merges.get(&(pair[0], pair[1]))
                    && best.is_none_or(|(brank, _)| rank < brank)
                {
                    best = Some((rank, at));
                }
            }
            let Some((_, at)) = best else { break };
            let merged = tok.merges[&(ids[at], ids[at + 1])].0;
            ids.remove(at + 1);
            ids[at] = merged;
        }
        ids
    }

    #[test]
    fn fast_encode_matches_the_naive_reference() {
        // Overlapping merges are where greedy encoders go wrong — "aaaa"
        // chains merge differently depending on scan order.
        let corpus = "aaaa aaaa bbbb abab abba baab aab aaab";
        let tok = Tokenizer::train(corpus, 40).unwrap();
        for text in ["aaaa", "aaab", "ababab", "baab aaab aaaa", "a", "bbbb aaaa"] {
            assert_eq!(
                tok.encode(text).unwrap(),
                encode_naive(&tok, text),
                "fast and naive encoders agree on `{text}`"
            );
        }
    }

    #[test]
    fn unseen_character_errors_in_plain_words() {
        let tok = Tokenizer::train("abc", 10).ok();
        let tok = match tok {
            Some(t) => t,
            None => Tokenizer::train("abcdef", 10).unwrap(),
        };
        assert!(tok.encode("x").is_err());
    }
}
