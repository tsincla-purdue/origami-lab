export { apply, validate, propose, initialState, ENGINE_REVISION, NUMERICS } from './engine';
export type { Move, PaperState, Validation } from './engine';
export { cornerPackets } from './packets';
export type { MaterialPacket } from './packets';
export { activeFoldAttempts, createExperiment, recordMove, recordUnfold, canUnfold, recordFlip, canFlip, recordMark, recordRemoveMark, undoMove, stateAt, importExperiment, serializeExperiment, setPaperStyle } from './experiment';
export { paperInView } from './paper-pose';
export type { PaperPose } from './paper-pose';
export type { Experiment, Attempt } from './experiment';
export { inspectGeometry, realizeMarkedPerpendicular } from './proof-geometry';
export type { GeometryCheckOptions, GeometryEvidence, GeometryReport } from './proof-geometry';
export { materialIntersections, visibleMaterialMarks } from './material-points';
export type { MaterialMark } from './material-points';
export { PAPER_STYLES, DEFAULT_PAPER_STYLE, isPaperStyle } from './paper-style';
export type { PaperStyle } from './paper-style';
export { PRESETS } from './presets';
export { exportFold } from './fold-format';
export { solveCreaseThroughPoints, solvePointOntoLine } from './constraints';
export type { ConstraintResult, ConstraintSolution } from './constraints';
export { solveLineOntoLine, solvePerpendicularThroughPoint, resolveLineFold } from './line-constraints';
export type { LineFoldIntent, LineReference } from './line-constraints';
export { createTactileSession, replayTactileTrajectory, TACTILE_VERSION } from './tactile';
export type {
  TactileCommand, TactileContact, TactileEvent, TactileFeedback, TactileHand, TactileNoOpReason, TactileOptions, TactileSnap, TactileTrajectory,
} from './tactile';
