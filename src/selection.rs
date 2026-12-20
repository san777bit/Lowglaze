//! Selected triangles. While some are selected, painting and fills stay inside them.

/// One bit per triangle, in the layout the paint shader reads.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Selection {
    bits: Vec<u32>,
    triangles: usize,
    count: usize,
}

/// How a click changes the selection.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Change {
    Replace,
    Add,
    Remove,
}

impl Selection {
    pub fn new(triangles: usize) -> Self {
        Self { bits: vec![0; triangles.div_ceil(32).max(1)], triangles, count: 0 }
    }

    pub fn bits(&self) -> &[u32] {
        &self.bits
    }

    pub fn count(&self) -> usize {
        self.count
    }

    pub fn is_empty(&self) -> bool {
        self.count == 0
    }

    pub fn contains(&self, t: u32) -> bool {
        (self.bits[t as usize / 32] >> (t % 32)) & 1 == 1
    }

    fn set(&mut self, t: u32, on: bool) {
        if (t as usize) < self.triangles && self.contains(t) != on {
            self.bits[t as usize / 32] ^= 1 << (t % 32);
            self.count = if on { self.count + 1 } else { self.count - 1 };
        }
    }

    pub fn apply(&mut self, change: Change, triangles: &[u32]) {
        if change == Change::Replace {
            self.clear();
        }
        triangles.iter().for_each(|&t| self.set(t, change != Change::Remove));
    }

    pub fn clear(&mut self) {
        self.bits.fill(0);
        self.count = 0;
    }

    pub fn select_all(&mut self) {
        (0..self.triangles as u32).for_each(|t| self.set(t, true));
    }

    pub fn invert(&mut self) {
        (0..self.triangles as u32).for_each(|t| self.set(t, !self.contains(t)));
    }

    /// The listed triangles that may be painted: all of them when nothing is selected.
    pub fn limit(&self, triangles: Vec<u32>) -> Vec<u32> {
        if self.is_empty() {
            return triangles;
        }
        triangles.into_iter().filter(|&t| self.contains(t)).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn changes_and_counts() {
        let mut s = Selection::new(40);
        assert!(s.is_empty());
        assert_eq!(s.limit(vec![1, 2]), [1, 2], "nothing selected limits nothing");
        s.apply(Change::Replace, &[1, 2, 33]);
        assert_eq!((s.count(), s.bits()), (3, &[0b110, 0b10][..]));
        s.apply(Change::Add, &[2, 5]);
        s.apply(Change::Remove, &[1, 39]);
        assert_eq!(s.count(), 3);
        assert_eq!(s.limit(vec![1, 2, 5, 6]), [2, 5]);
        s.apply(Change::Replace, &[7, 50]);
        assert_eq!(s.count(), 1, "triangles past the end are ignored");
        s.invert();
        assert_eq!(s.count(), 39);
        assert!(!s.contains(7) && s.contains(0) && s.contains(39));
        s.select_all();
        assert_eq!(s.count(), 40);
        s.clear();
        assert!(s.is_empty() && s.bits().iter().all(|&b| b == 0));
    }
}
