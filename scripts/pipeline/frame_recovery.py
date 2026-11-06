"""Recover a page's frame structure from its region masks.

A printed page is nested blocks: columns side by side, bands stacked inside them,
sub-columns inside those. This works that construction backwards from segmentation
masks and reads the result depth-first, so reading order follows from the structure
and no global column grid is needed.

    top matter   headers, and headlines or short regions on a header's row, read first
    HStack       a block splits left and right at a gutter
    VStack       regions crossing a gutter, or as wide as their block, divide the
                 block into bands, each of which is split again

A gutter is a narrow dip in mask density below both neighbours. It has to be local:
a half-height column looks low against the whole page, and full-width regions above
and below a nested list partly fill the list's gutter. Density comes from each
unit's core, because touching columns show no dip until their edges are trimmed.

Top matter is deliberately narrow. Its only job is to stop masthead lines falling into
the columns: anything else is placed by the tree, and a block with no columns simply
reads top to bottom, with regions on the same row read left to right.

Segmentation can return one region as disconnected pieces in different columns. As
one unit it spans the page and breaks the structure around it, so a region with
pieces on both sides of a gutter is cut in two there, each connected piece going to
its side. Pieces in the same column stay together, and a half that spans another
gutter is cut again when that gutter is reached.
Tables and lists are never split, because their own ruled or aligned columns look
like gutters, and their cells only make sense together. Nor are regions in many
pieces, or regions the model is confident in: both are usually widely spaced display
type rather than misjoined text. Any of these stays whole if it breaches a gutter, on
the side holding most of its area, so that it cannot divide the page.

Depends only on numpy and scipy. Masks are boolean arrays in one shared page frame.

    layout = recover(masks, labels, confidences)
    layout.units           units in reading order; split regions appear as parts
    layout.region_ranks()  a rank per input region, from its largest part
"""

from dataclasses import dataclass, field

import numpy as np
from scipy import ndimage

EIGHT_CONNECTED = np.ones((3, 3), dtype=int)


@dataclass(frozen=True)
class Settings:
    """Thresholds, as fractions of the page unless noted, and the label names."""

    window: float = 0.03  # neighbourhood a dip is compared against
    dip: float = 0.5  # a dip is at most this share of both neighbours
    min_side: float = 0.05  # occupied width needed on each side of a gutter
    trim: float = 0.02  # share of a unit's area ignored at each side, for density
    cross: float = 0.15  # share of a unit's area on both sides that makes it cross
    wide: float = 0.75  # share of its block's width that makes a unit a divider
    min_piece: float = 0.02  # specks below this share of a region are not counted as pieces
    breach_piece: float = 0.1  # share of a region's area needed on each side to breach
    max_pieces: int = 4  # a region in more pieces than this is never split
    max_split_confidence: float = 0.9  # a region at or above this is never split
    same_row: float = 0.5  # share of the shorter unit's height two units must overlap
    max_stray_height: float = 0.03  # top matter strays are shorter than this
    header_label: str = "header"
    headline_label: str = "headline"
    unsplit_labels: tuple[str, ...] = ("table", "list")


@dataclass
class Unit:
    """One leaf of the frame tree: a whole region, or one part of a split region."""

    region: int
    label: str
    mask: np.ndarray
    confidence: float = 0.0
    is_piece: bool = False
    profile: np.ndarray = field(init=False)
    x: float = field(init=False)
    y: float = field(init=False)
    w: float = field(init=False)
    h: float = field(init=False)

    def __post_init__(self) -> None:
        height, width = self.mask.shape
        cols = np.flatnonzero(self.mask.any(axis=0))
        rows = np.flatnonzero(self.mask.any(axis=1))
        self.x, self.y = cols[0] / width, rows[0] / height
        self.w = (cols[-1] - cols[0] + 1) / width
        self.h = (rows[-1] - rows[0] + 1) / height
        self.profile = self.mask.sum(axis=0).astype(float)


@dataclass
class Layout:
    units: list[Unit]  # in reading order
    tree: list  # the body's nested blocks, as lists of indices into `units`
    n_top: int  # the first n_top units are top matter
    n_regions: int

    def region_ranks(self) -> np.ndarray:
        """A rank per input region, placing each split region by its largest part."""
        position: dict[int, tuple[float, int]] = {}
        for rank, unit in enumerate(self.units):
            area = float(unit.profile.sum())
            if unit.region not in position or area > position[unit.region][0]:
                position[unit.region] = (area, rank)
        ranked = sorted(position, key=lambda region: position[region][1])
        ranks = np.empty(self.n_regions, dtype=int)
        ranks[ranked] = np.arange(self.n_regions)
        return ranks

    def split_regions(self) -> list[int]:
        return sorted({unit.region for unit in self.units if unit.is_piece})


def same_row(a: Unit, b: Unit, share: float) -> bool:
    """Whether two units overlap vertically by this share of the shorter one."""
    overlap = min(a.y + a.h, b.y + b.h) - max(a.y, b.y)
    return overlap >= share * min(a.h, b.h)


def top_to_bottom(units: list[Unit], ids: list[int], s: "Settings") -> list[int]:
    """Read rows downwards, and units sharing a row left to right."""
    rows: list[list[int]] = []
    for i in sorted(ids, key=lambda i: units[i].y):
        if rows and same_row(units[rows[-1][0]], units[i], s.same_row):
            rows[-1].append(i)
        else:
            rows.append([i])
    return [i for row in rows for i in sorted(row, key=lambda i: units[i].x)]


def pieces(mask: np.ndarray, min_share: float) -> list[np.ndarray]:
    """Connected parts of a mask, largest first, without negligible specks."""
    rows = np.flatnonzero(mask.any(axis=1))
    cols = np.flatnonzero(mask.any(axis=0))
    window = (slice(rows[0], rows[-1] + 1), slice(cols[0], cols[-1] + 1))
    labels, count = ndimage.label(mask[window], structure=EIGHT_CONNECTED)
    if count == 1:
        return [mask]
    areas = ndimage.sum(mask[window], labels, range(1, count + 1))
    ranked = sorted(zip(areas, range(1, count + 1)), reverse=True)
    kept = [k for area, k in ranked if area / mask.sum() >= min_share] or [ranked[0][1]]

    parts = []
    for k in kept:
        part = np.zeros_like(mask)
        part[window] = labels == k
        parts.append(part)
    return parts


class _Builder:
    """Builds the tree, growing `units` as breaching regions are split."""

    def __init__(self, units: list[Unit], settings: Settings):
        self.units = units
        self.s = settings

    def core(self, unit: Unit) -> np.ndarray:
        cumulative = np.cumsum(unit.profile) / unit.profile.sum()
        keep = (cumulative > self.s.trim) & (cumulative < 1 - self.s.trim)
        return np.where(keep, unit.profile, 0.0)

    def gutters(self, density: np.ndarray) -> list[tuple[int, int]]:
        """Runs of x that dip below both neighbours, with enough page either side."""
        occupied = np.flatnonzero(density > 0)
        if occupied.size == 0:
            return []
        width = len(density)
        lo, hi = occupied[0], occupied[-1]
        reach = max(3, int(self.s.window * width))

        low = np.zeros(width, dtype=bool)
        for x in range(lo + 1, hi):
            left = density[max(lo, x - reach) : x].max()
            right = density[x + 1 : min(hi, x + reach) + 1].max()
            low[x] = density[x] <= self.s.dip * min(left, right)

        runs = []
        i = lo
        while i <= hi:
            if not low[i]:
                i += 1
                continue
            j = i
            while j + 1 <= hi and low[j + 1]:
                j += 1
            left_side = (density[lo:i] > 0).sum() / width
            right_side = (density[j + 1 : hi + 1] > 0).sum() / width
            if left_side >= self.s.min_side and right_side >= self.s.min_side:
                runs.append((i, j))
            i = j + 1
        return runs

    def halves(self, unit: Unit, cut: int) -> tuple[np.ndarray, np.ndarray]:
        """The unit's mask cut at x, with each connected piece kept whole on its side."""
        left, right = np.zeros_like(unit.mask), np.zeros_like(unit.mask)
        for part in pieces(unit.mask, 0.0):
            side = left if np.flatnonzero(part.any(axis=0)).mean() < cut else right
            side |= part
        return left, right

    def breaches(self, unit: Unit, cut: int) -> bool:
        """Whether a substantial share of this unit lies on each side of the cut."""
        columns = np.flatnonzero(unit.profile)
        if not columns[0] < cut < columns[-1]:
            return False
        left, right = self.halves(unit, cut)
        return min(left.sum(), right.sum()) / unit.mask.sum() >= self.s.breach_piece

    def can_split(self, unit: Unit) -> bool:
        if unit.label in self.s.unsplit_labels:
            return False
        if unit.confidence >= self.s.max_split_confidence:
            return False
        return len(pieces(unit.mask, self.s.min_piece)) <= self.s.max_pieces

    def cut_in_two(self, ids: list[int], breaching: list[int], cut: int) -> list[int]:
        kept = [i for i in ids if i not in set(breaching)]
        for i in breaching:
            unit = self.units[i]
            for half in self.halves(unit, cut):
                self.units.append(Unit(unit.region, unit.label, half, unit.confidence, is_piece=True))
                kept.append(len(self.units) - 1)
        return kept

    def bands(self, ids: list[int], dividers: list[int]) -> list:
        """VStack: the dividers cut the block into bands, each split again."""
        dividers = sorted(dividers, key=lambda i: self.units[i].y)
        rest = [i for i in ids if i not in set(dividers)]
        tree = []
        previous = -1.0
        for divider in dividers:
            top = self.units[divider].y
            band = [i for i in rest if previous <= self.units[i].y < top]
            if band:
                tree.append(self.split(band))
            tree.append([divider])
            previous = top
        band = [i for i in rest if self.units[i].y >= previous]
        if band:
            tree.append(self.split(band))
        return tree

    def split(self, ids: list[int]) -> list:
        """Return the frame tree of a block as nested lists of unit indices."""
        if len(ids) < 2:
            return list(ids)

        density = sum(self.core(self.units[i]) for i in ids)
        best = None
        for start, end in self.gutters(density):
            cut = (start + end) // 2
            left, right, crossing, breaching = [], [], [], []
            for i in ids:
                unit = self.units[i]
                breach = self.breaches(unit, cut)
                if breach and self.can_split(unit):
                    breaching.append(i)
                    continue
                share = unit.profile[:cut].sum() / unit.profile.sum()
                if not breach and self.s.cross <= share <= 1 - self.s.cross:
                    crossing.append(i)
                elif share > 0.5:
                    left.append(i)
                else:
                    right.append(i)
            blocked = sum(self.units[i].profile.sum() for i in crossing)
            cost = (blocked, density[start : end + 1].mean())
            if best is None or cost < best[0]:
                best = (cost, cut, left, right, crossing, breaching)

        if best is None:
            # No gutter, but block-wide units can hide one inside a band.
            x0 = min(self.units[i].x for i in ids)
            x1 = max(self.units[i].x + self.units[i].w for i in ids)
            wide = [i for i in ids if self.units[i].w >= self.s.wide * (x1 - x0)]
            if not wide or len(wide) == len(ids):
                return top_to_bottom(self.units, ids, self.s)
            return self.bands(ids, wide)

        _, cut, left, right, crossing, breaching = best
        if breaching:
            return self.split(self.cut_in_two(ids, breaching, cut))
        if crossing:
            return self.bands(ids, crossing)
        if not left or not right:
            return top_to_bottom(self.units, ids, self.s)
        return [self.split(left), self.split(right)]


def top_matter(units: list[Unit], s: Settings) -> list[int]:
    """Indices of the masthead: headers, and what shares a row with one.

    Headlines of any height join, and other regions only if short, because tall text
    touching a header's row is body text.
    """
    headers = [u for u in units if u.label == s.header_label]

    def belongs(unit: Unit) -> bool:
        if unit.label == s.header_label:
            return True
        if unit.label != s.headline_label and unit.h >= s.max_stray_height:
            return False
        return any(same_row(unit, header, s.same_row) for header in headers)

    return [i for i, unit in enumerate(units) if belongs(unit)]


def flatten(tree: list):
    for node in tree:
        if isinstance(node, list):
            yield from flatten(node)
        else:
            yield node


def reindex(tree: list, position: dict[int, int]) -> list:
    return [reindex(n, position) if isinstance(n, list) else position[n] for n in tree]


def recover(
    masks: list[np.ndarray],
    labels: list[str],
    confidences: list[float] | None = None,
    settings: Settings = Settings(),
) -> Layout:
    """Recover the frame tree of one page. Masks must be non-empty.

    Without confidences, every region is treated as eligible for splitting.
    """
    scores = confidences if confidences is not None else [0.0] * len(masks)
    units = [Unit(i, *region) for i, region in enumerate(zip(labels, masks, scores))]

    top = top_to_bottom(units, top_matter(units, settings), settings)
    taken = set(top)
    builder = _Builder(units, settings)
    tree = builder.split([i for i in range(len(masks)) if i not in taken])

    sequence = top + list(flatten(tree))
    position = {unit: rank for rank, unit in enumerate(sequence)}
    return Layout(
        [units[i] for i in sequence], reindex(tree, position), len(top), len(masks)
    )
