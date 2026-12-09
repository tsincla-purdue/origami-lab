# Stage 2.8 — Visual and tactile exploration

Add `--stage28` to the usual `node scripts/continual-lifetime.mjs` command on an independent copy of the chosen lifetime. Build the host with `npm run worldmodel:build` first. Select the sheet duration through the existing `--paper-decisions` option and paper policy. To compare behavior, start two copies from the same generation with the same sheet duration and visitor conditions, and enable Stage 2.8 on one copy. A saved Stage 2.8 generation resumes with the same flag. The first intervention episode starts with the tactile posterior restored from the supplied lifetime and a newly initialized visual head. Prior episodes have no saved sheet-specific sensory state to import.

## What she sees and remembers

The camera paints a black band 0.023 sheet units wide inside the original perimeter. Each folded piece carries its share of that band, and a nearer surface covers whatever is underneath. A free edge can therefore be visible against paper of the same pigment. The front and back retain their existing pigments. An unfolded crease leaves a tactile landmark. The optical mode is recorded on the canonical episode so live capture, replay, and compact social evidence use the same renderer.

On a continuing sheet the checkpoint carries the bounded spatial maps, their clocks and grip state, the recurrent sensory state, previously sensed motor locations, and the map of recent surprises. The next episode resumes from these at the handoff without advancing the recurrent model twice on the same action. A fresh sheet starts with empty sheet memory. The ordinary contact-map invalidation at accepted transformations still applies because paper can move relative to the hand. Episode familiarity counters retain their existing reset schedule. An incomplete handoff starts the next computational episode with a fresh sensory context.

## What changes a choice

The visual head predicts the change in the frozen 16 × 16 feature field between consecutive visible observations. Its 64 fixed nonlinear features combine the pooled visual observation and motor state with the proposed primitive and the visual samples along its path. Initialization uses visible pairs in the developmental training split and calibrates a residual scale per field location on the validation split. These historical data have the original optics. Subsequent eligible autonomous observations update the visual posterior under the new optics. The existing tactile head continues learning from its original posterior.

Each candidate receives three terms:

1. The existing habituated tactile information gain.
2. Independent visual information gain, weighted by the empirical probability of a visible outcome for this primitive and current hand mode. A missing initial frame contributes zero prospective visual gain.
3. The largest remembered surprise sampled at the candidate destination or along its movement path.

Each gain is divided by half the logarithm of one plus its head's mean reference leverage, computed against the developmental feature Gram matrix. This gives the two channels comparable units even when their observation counts differ. The three terms have equal coefficients in this first intervention. The ordinary random exploration decision still applies.

Once the action resolves, Clydie compares the visual prediction with the field she observed. Each field cell gets its channel-averaged squared residual divided by its validation scale. Tactile surprise uses the analogous tactile prediction error divided by the existing noise estimate, placed at the sensed hand position. Attention at a location takes the larger of its two sensory signals. Only excess error above the reference scale contributes, using a bounded logarithmic response; previous attention halves per completed action. When vision returns after a gap the sealed adaptive temporal forecast supplies the comparison. A missing outcome has no visual residual. Human actions can change immediate attention and sensory memory. Only completed autonomous actions update posterior statistics, and a visual posterior update requires both frames to be visible.

Candidate choice logs include the selected score components. Completed decisions include separate surprise measurements and the visual forecast source. Episode metrics record visual posterior count, visible outcomes, mean surprise and whether sheet memory carried across the boundary. No fold count, crease label, or facet count enters the new curiosity score. Post-intervention fold retention, local investigation, repetitive reversals and transfer are behavioral outcomes to measure.
