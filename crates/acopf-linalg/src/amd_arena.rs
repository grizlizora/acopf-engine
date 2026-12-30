/// Flat arena and intrusive O(1) degree bucket primitives for Quotient-Graph AMD.
pub struct AmdBuckets {
    pub head: Vec<i32>,
    pub next: Vec<i32>,
    pub prev: Vec<i32>,
    pub deg: Vec<usize>,
    pub max_d: usize,
    pub min_d: usize,
}

impl AmdBuckets {
    pub fn new(n: usize, max_d: usize) -> Self {
        Self {
            head: vec![-1; max_d + 1],
            next: vec![-1; n],
            prev: vec![-1; n],
            deg: vec![0; n],
            max_d,
            min_d: max_d,
        }
    }

    #[inline]
    pub fn insert(&mut self, i: usize, d: usize) {
        let d = d.min(self.max_d);
        self.deg[i] = d;
        let h = self.head[d];
        self.next[i] = h;
        self.prev[i] = -1;
        if h >= 0 { self.prev[h as usize] = i as i32; }
        self.head[d] = i as i32;
        if d < self.min_d { self.min_d = d; }
    }

    #[inline]
    pub fn remove(&mut self, i: usize) {
        let d = self.deg[i];
        let (p, nx) = (self.prev[i], self.next[i]);
        if p >= 0 { self.next[p as usize] = nx; } else { self.head[d] = nx; }
        if nx >= 0 { self.prev[nx as usize] = p; }
        self.next[i] = -1;
        self.prev[i] = -1;
    }

    #[inline]
    pub fn pop_min(&mut self) -> Option<usize> {
        while self.min_d <= self.max_d && self.head[self.min_d] < 0 { self.min_d += 1; }
        if self.min_d > self.max_d { return None; }
        let p = self.head[self.min_d] as usize;
        self.remove(p);
        Some(p)
    }
}

/// In-place arena compaction (`garbage_collect`) for Quotient-Graph `iw: Vec<u32>`.
pub fn ensure_arena(iw: &mut Vec<u32>, pfree: &mut usize, pe: &mut [i32], len: &[usize], need: usize) {
    if *pfree + need <= iw.len() { return; }
    let mut live: Vec<(usize, usize)> = (0..pe.len())
        .filter(|&i| pe[i] >= 0 && len[i] > 0)
        .map(|i| (pe[i] as usize, i))
        .collect();
    live.sort_unstable_by_key(|&(pos, _)| pos);
    let mut dst = 0usize;
    for (src, i) in live {
        let l = len[i];
        if src != dst { iw.copy_within(src..src + l, dst); }
        pe[i] = dst as i32;
        dst += l;
    }
    *pfree = dst;
    if *pfree + need > iw.len() { iw.resize((*pfree + need) * 2 + 64, 0); }
}
