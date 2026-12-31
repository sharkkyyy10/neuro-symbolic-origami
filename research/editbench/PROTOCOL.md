# Edit agreement: protocol

Fixed on 2026-12-31, before any method was run on the 200 test parts. Later changes go under
"Changes" at the end, with the reason.

## Question

A recovered CAD program can match a shape and still not behave like the original when a dimension
changes. When the same change is made to the original's construction history and to the recovered
program, does the same material appear and disappear?

## What is already known

- ABRA-CAD (arXiv 2611.37420, Tables 16 and 17) raises one dimension of a reference part by 10%
  (its largest through hole, or its main extent), makes the same edit in recovered programs on 150
  parts, and scores pass or fail. This is the closest work. It takes the edit from the final shape.
- HistCAD (arXiv 2602.19171) checks whether constraints survive an edit.
- InverseCSG (SIGGRAPH Asia 2018) shows edited results without scoring them.

What this test adds: edits come from the recorded construction history, so any feature can be edited,
cuts included; the reference is the original rebuilt with that edit; the score is graded; there are
three edit sizes. It is not the first edit test for recovered CAD and must not be described as one.

## Parts

- Source: Fusion 360 Gallery reconstruction test split, 1,725 parts.
- 200 parts at random within three levels: 67 with 1 extrude, 67 with 2-3, 66 with 4 or more. Seed
  20270101. Every part examined for the 50-part pilot is excluded; the pilot is the development set.
- A part is kept only if our rebuild matches Fusion's stored volume and bounding box within 0.2%.
  Exclusions are counted with reasons.
- An edited original changes one stored number and rebuilds the rest as recorded. Sketch planes that
  a designer might have tied to the edited face do not move, because the data does not record that.

## Edits

Up to two extrude distances and one circle radius per part, drawn from a seed made from the part's
id, each raised by 10, 25 and 50%. Dropped for every method: edits whose original fails to rebuild,
and edits that leave the original unchanged (IoU above 0.995).

## Methods

| Name | Input | Setting |
|---|---|---|
| CAD-Recode v1.5 | 256 points | greedy |
| cadrille, RL checkpoint | the same 256 points | greedy |
| CADReasoner, point-cloud checkpoint | target mesh, 128 + 128 points a step | greedy, 3 steps, best Chamfer to the input |
| Origami search (ours) | exact distance grid | direct fit, no neural field (the pilot found no gain from it) |

Inputs differ, so this is not a contest under equal conditions. Ours sees more than the others.
CADReasoner's authors also draw four samples a step; we use one.

## Matching

Fixed rule, the same for all methods, using only the edit's description and the recovered program:

- Extrude edit: a dimension along the edit direction (|cos| at least 0.9) whose own solid overlaps
  the edited feature's region most, at least 0.3 IoU. It gets the same change in length, at the same end.
- Radius edit: a circle or cylinder on the same axis with a radius within a factor of two, scaled by
  the same factor.
- Otherwise the edit is unmatched. A dimension shared by several copies changes them all.

## Scores

Volumes are measured on a grid fitted to each part (`fitgrid.py`).

- **Primary: edit agreement.** Material added by both edits plus material removed by both, over
  material added or removed by either. 0 when unmatched, when the edit fails to rebuild, or when the
  method produced no valid program.
- Secondary: match rate; gain in IoU with the edited original over not editing; share of edits that
  fail or lower that IoU by more than 0.002; shape IoU before editing.

Means are over edits. Intervals are 95% bootstrap over parts (2,000 resamples, seed 7). Method
differences are paired by part. All parts count, including those a method fails on.

## Planned analyses

1. Edit agreement per method, and all paired differences.
2. **Does shape overlap predict edit agreement?** Spearman correlation per method between a part's
   shape IoU and its mean agreement; and mean agreement on parts with shape IoU of at least 0.9 and
   0.95. Expectation from the pilot: agreement stays well below 1 even there (about 0.65).
3. Agreement by level, edit kind, operation and edit size.
4. Checks: overlap threshold 0.5 instead of 0.3; dropping parts whose volume the grid gets wrong by
   more than 10%.

A null or unwelcome result is reported as it stands. If analysis 2 shows that shape overlap predicts
agreement well, the paper's main claim fails, and the write-up says so.

## Data

The Fusion 360 Gallery licence does not allow redistribution, so only code and part ids can be shared.
The official download has been returning 403, so parts came from a public mirror whose `code` column
holds the original JSON.

## Changes

All made on 2026-12-31, after the first scoring of the test parts. No model was run again.

1. **Radius matching (a fault).** The rule ranked circles on the same axis by how well their whole
   feature overlapped the edited one. In a tube drawn as two circles in one sketch these tie, so an
   edit of the bore could go to the outer wall. Now the closest radius wins, and overlap decides only
   between radii within 5% of the closest. The change applies to every method. The paper gives the
   numbers from before and after.
2. **Related work.** MiCADangelo (arXiv 2510.23429, NeurIPS 2025) moves one sketch point in recovered
   and in reference models and compares the edited solids, on 1,000 single-extrusion parts. So
   comparing with the edited original is not new. What remains new here is dimension edits on
   recorded multi-feature histories, scoring only the material that changed, and comparing released
   models on it.
3. **Extra analysis.** `causes.py` sorts low-agreement edits by cause. It was written after the first
   results and is reported as exploratory.
4. **Detached pieces.** `loose.py` finds edits that split the edited original into more pieces (12 of
   1,027) and repeats the main numbers without them. Exploratory.
5. **Upper bound.** The matching rule scored edits to the depth of a cut near 0 for the released
   models. A worked example showed that one ordinary dimension reproduces the edit, which the rule
   cannot find because it belongs to the neighbouring solid. `oracle.py` tries every single dimension
   for low-scoring distance edits and keeps the best. The rule and its scores are unchanged; the
   paper reports both, and claims about cuts rest on the upper bound.
