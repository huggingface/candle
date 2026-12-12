//! CTC forced alignment: the most likely frame-by-frame path that spells out a given label
//! sequence (Viterbi over the usual blank-interleaved CTC graph). Equivalent to torchaudio's
//! `forced_align` followed by `merge_tokens`.

/// For each label, the (start, end) frames it occupies, end exclusive. `log_probs` is
/// row-major (frames, classes). Returns `None` if the labels can't fit in the frames.
pub fn align(
    log_probs: &[f32],
    classes: usize,
    labels: &[u32],
    blank: u32,
) -> Option<Vec<(usize, usize)>> {
    let frames = log_probs.len() / classes;
    let n = labels.len();
    if n == 0 {
        return Some(Vec::new());
    }
    // Extended sequence: blank, l0, blank, l1, ..., blank.
    let s_len = 2 * n + 1;
    let ext = |s: usize| {
        if s.is_multiple_of(2) {
            blank
        } else {
            labels[s / 2]
        }
    };
    let repeats = labels.windows(2).filter(|w| w[0] == w[1]).count();
    if frames < n + repeats {
        return None;
    }
    let lp = |t: usize, c: u32| log_probs[t * classes + c as usize];

    let neg = f32::NEG_INFINITY;
    let mut prev = vec![neg; s_len];
    let mut cur = vec![neg; s_len];
    // back[t][s] = how far back (0, 1 or 2 states) the best path into (t, s) came from.
    let mut back = vec![0u8; frames * s_len];
    prev[0] = lp(0, blank);
    prev[1] = lp(0, ext(1));
    for t in 1..frames {
        for s in 0..s_len {
            let mut best = prev[s];
            let mut step = 0u8;
            if s >= 1 && prev[s - 1] > best {
                best = prev[s - 1];
                step = 1;
            }
            if s >= 2 && ext(s) != blank && ext(s) != ext(s - 2) && prev[s - 2] > best {
                best = prev[s - 2];
                step = 2;
            }
            cur[s] = if best == neg {
                neg
            } else {
                best + lp(t, ext(s))
            };
            back[t * s_len + s] = step;
        }
        std::mem::swap(&mut prev, &mut cur);
    }

    // End on the last label or the trailing blank.
    let mut s = if prev[s_len - 1] >= prev[s_len - 2] {
        s_len - 1
    } else {
        s_len - 2
    };
    if prev[s] == neg {
        return None;
    }
    let mut path = vec![0usize; frames];
    for t in (0..frames).rev() {
        path[t] = s;
        if t > 0 {
            s -= back[t * s_len + s] as usize;
        }
    }

    // Merge runs of the same (odd, i.e. non-blank) state into one span per label.
    let mut spans = vec![(usize::MAX, 0usize); n];
    for (t, &s) in path.iter().enumerate() {
        if s % 2 == 1 {
            let span = &mut spans[s / 2];
            span.0 = span.0.min(t);
            span.1 = t + 1;
        }
    }
    if spans.iter().any(|s| s.0 == usize::MAX) {
        return None;
    }
    Some(spans)
}

/// Like [`align`], but returns times in seconds given the duration of one frame. When the
/// labels need more frames than there are (very fast speech), each frame is split in two, as
/// the reference implementation does.
pub fn align_secs(
    log_probs: &[f32],
    classes: usize,
    labels: &[u32],
    blank: u32,
    frame_secs: f64,
) -> Option<Vec<(f64, f64)>> {
    let frames = log_probs.len() / classes;
    let repeats = labels.windows(2).filter(|w| w[0] == w[1]).count();
    let (spans, step) = if frames >= labels.len() + repeats {
        (align(log_probs, classes, labels, blank)?, frame_secs)
    } else {
        let doubled: Vec<f32> = log_probs
            .chunks(classes)
            .flat_map(|r| r.iter().chain(r))
            .copied()
            .collect();
        (align(&doubled, classes, labels, blank)?, frame_secs / 2.0)
    };
    Some(
        spans
            .into_iter()
            .map(|(s, e)| (s as f64 * step, e as f64 * step))
            .collect(),
    )
}

/// log-softmax over each row of a (frames, classes) matrix.
pub fn log_softmax_rows(logits: &mut [f32], classes: usize) {
    for row in logits.chunks_mut(classes) {
        let max = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let lse = max + row.iter().map(|x| (x - max).exp()).sum::<f32>().ln();
        for x in row.iter_mut() {
            *x -= lse;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn onehot(path: &[u32], classes: usize) -> Vec<f32> {
        let mut v = vec![-10f32; path.len() * classes];
        for (t, &c) in path.iter().enumerate() {
            v[t * classes + c as usize] = 0.0;
        }
        v
    }

    #[test]
    fn follows_the_obvious_path() {
        // classes: 0 = a, 1 = b, 2 = blank
        let lp = onehot(&[2, 0, 0, 2, 1, 2], 3);
        assert_eq!(align(&lp, 3, &[0, 1], 2), Some(vec![(1, 3), (4, 5)]));
    }

    #[test]
    fn repeated_labels_need_a_blank_between() {
        let lp = onehot(&[0, 2, 0], 3);
        assert_eq!(align(&lp, 3, &[0, 0], 2), Some(vec![(0, 1), (2, 3)]));
        assert_eq!(align(&onehot(&[0, 0], 3), 3, &[0, 0], 2), None);
    }
}
