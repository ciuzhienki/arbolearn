//! Coordinates shared by the square learner and the export transforms.

pub(crate) const VIEWS: usize = 8;

#[derive(Clone, Copy)]
pub(super) struct View(pub(super) usize);

impl View {
    // Transpose first, then reflect columns and rows independently.
    // Slots after the physical cells are fixed (e.g. pass and values).
    pub(super) fn cell(self, i: usize, side: usize) -> usize {
        if i >= side * side {
            return i;
        }
        let (mut y, mut x) = (i / side, i % side);
        if self.0 & 1 != 0 {
            std::mem::swap(&mut x, &mut y);
        }
        if self.0 & 2 != 0 {
            x = side - 1 - x;
        }
        if self.0 & 4 != 0 {
            y = side - 1 - y;
        }
        y * side + x
    }
}
