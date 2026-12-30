use crate::sparse::SymCscMatrix;

/// Accumulates symmetric matrix triplets (folded automatically into upper triangle).
#[derive(Debug, Clone)]
pub struct TripletBuilder {
    pub n: usize,
    entries: Vec<(usize, usize, f64)>,
}

impl TripletBuilder {
    pub fn new(n: usize) -> Self { Self { n, entries: Vec::with_capacity(n * 6) } }

    #[inline]
    pub fn add(&mut self, i: usize, j: usize, val: f64) {
        if val == 0.0 { return; }
        let (r, c) = if i <= j { (i, j) } else { (j, i) };
        self.entries.push((c, r, val));
    }

    /// Adds a triplet preserving structural zeros (e.g. `sin(0)=0`) for stable symbolic patterns.
    #[inline]
    pub fn add_structural(&mut self, i: usize, j: usize, val: f64) {
        let (r, c) = if i <= j { (i, j) } else { (j, i) };
        self.entries.push((c, r, val));
    }

    pub fn build(self) -> SymCscMatrix { self.build_inner(false) }

    pub fn build_structural(mut self) -> SymCscMatrix {
        for j in 0..self.n { self.entries.push((j, j, 0.0)); }
        self.build_inner(true)
    }

    /// Builds structural CSC with diagonal slots via O(m + n) column-bucket counting sort (`M3`, bit-identical).
    pub fn build_structural_with_map(mut self) -> (SymCscMatrix, Vec<u32>) {
        let n = self.n;
        for j in 0..n { self.entries.push((j, j, 0.0)); }
        let m = self.entries.len();
        let mut bptr = vec![0usize; n + 1];
        for &(c, _, _) in &self.entries { bptr[c + 1] += 1; }
        for c in 0..n { bptr[c + 1] += bptr[c]; }
        let mut cur = bptr[..n].to_vec();
        let mut keys = vec![0u64; m];
        for (orig, &(c, r, _)) in self.entries.iter().enumerate() {
            keys[cur[c]] = ((r as u64) << 32) | (orig as u64);
            cur[c] += 1;
        }
        let mut col_ptr = vec![0usize; n + 1];
        let (mut row_idx, mut values) = (Vec::with_capacity(m), Vec::with_capacity(m));
        let mut slot_map = vec![0u32; m];
        for col in 0..n {
            col_ptr[col] = row_idx.len();
            let slice = &mut keys[bptr[col]..bptr[col + 1]];
            slice.sort_unstable();
            let mut k = 0usize;
            while k < slice.len() {
                let r = (slice[k] >> 32) as usize;
                let slot = row_idx.len() as u32;
                let mut sum = 0.0;
                while k < slice.len() && (slice[k] >> 32) as usize == r {
                    let orig = (slice[k] & 0xffff_ffff) as usize;
                    sum += self.entries[orig].2;
                    slot_map[orig] = slot;
                    k += 1;
                }
                row_idx.push(r);
                values.push(sum);
            }
        }
        col_ptr[n] = row_idx.len();
        let pattern_hash = crate::ordering_utils::compute_pattern_hash(&col_ptr, &row_idx);
        (SymCscMatrix { n, col_ptr, row_idx, values, pattern_hash }, slot_map)
    }

    /// Zero-sort O(nnz) scatter into an existing `SymCscMatrix` using a cached `slot_map`.
    pub fn scatter_into(&self, csc: &mut SymCscMatrix, slot_map: &[u32]) -> bool {
        if self.entries.len() + self.n != slot_map.len() { return false; }
        csc.values.fill(0.0);
        for (k, &(_, _, v)) in self.entries.iter().enumerate() {
            csc.values[slot_map[k] as usize] += v;
        }
        true
    }

    fn build_inner(mut self, keep_zeros: bool) -> SymCscMatrix {
        self.entries.sort_unstable_by(|a, b| a.0.cmp(&b.0).then(a.1.cmp(&b.1)));
        let mut col_ptr = vec![0usize; self.n + 1];
        let (mut row_idx, mut values) = (Vec::with_capacity(self.entries.len()), Vec::with_capacity(self.entries.len()));
        let mut iter = self.entries.into_iter().peekable();
        for col in 0..self.n {
            col_ptr[col] = row_idx.len();
            while let Some(&(c, r, v)) = iter.peek() {
                if c != col { break; }
                iter.next();
                let mut sum = v;
                while let Some(&(c2, r2, v2)) = iter.peek() {
                    if c2 == col && r2 == r { sum += v2; iter.next(); } else { break; }
                }
                if keep_zeros || sum != 0.0 || r == col { row_idx.push(r); values.push(sum); }
            }
        }
        col_ptr[self.n] = row_idx.len();
        let pattern_hash = crate::ordering_utils::compute_pattern_hash(&col_ptr, &row_idx);
        SymCscMatrix { n: self.n, col_ptr, row_idx, values, pattern_hash }
    }
}
