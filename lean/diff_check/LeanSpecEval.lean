-- Copyright 2026 SNARKLens Contributors
-- SPDX-License-Identifier: Apache-2.0
import SNARKLens.Tap
import SNARKLens.Steer

/-!
Executable differential-testing driver for the Lean 4 `SNARKLens` verifier specifications
(`SNARKLens.Tap.{tapCheckBounds, tapCheckSparseIndices, tapCheckCoordsRange, tapFoldWeightsDense,
tapFoldWeightsSparse, tapEvalRhs}` and `SNARKLens.Steer.{isCausal, steerCheckSpec, steerEvalGates,
steerEvalDelta}`).

Reads space-separated commands from a file and emits one line per command on stdout so
`run_diff_check.py` compares Lean's proven spec functions bit-for-bit against the compiled C++
verifier header `FlashProve/prover/mi/plan_rounds.h` (including full 192-bit Goldilocks `E`
arithmetic limbs `(c0, c1, c2)`).
-/

open SNARKLens

def parseNat? (s : String) : Option Nat := s.toNat?
def parseInt? (s : String) : Option Int := s.toInt?

def parseTapSite? : Nat → Option TapSiteId
  | 0 => some .residAttnIn
  | 1 => some .residMlpIn
  | 2 => some .attnOut
  | 3 => some .mlpGateSilu
  | 4 => some .mlpUp
  | _ => none

def parseWriteSite? : Nat → Option SteerWriteSite
  | 0 => some .postAttn
  | 1 => some .postFfn
  | _ => none

def parseTapRepr? : Nat → Option TapReprKind
  | 0 => some .dense
  | 1 => some .sparse
  | _ => none

def parseSteerRepr? : Nat → Option SteerReprKind
  | 0 => some .dense
  | 1 => some .sparse
  | _ => none

def parseGateMode? : Nat → Option SteerGateMode
  | 0 => some .const
  | 1 => some .condGt
  | 2 => some .condLt
  | 3 => some .condSpanMax
  | 4 => some .proportional
  | _ => none

def mkF (v : Nat) : GoldilocksF :=
  ⟨v % GOLDILOCKS_P, Nat.mod_lt _ goldilocks_p_pos⟩

def mkE (c0 c1 c2 : Nat) : GoldilocksE :=
  ⟨mkF c0, mkF c1, mkF c2⟩

def fmtE (e : GoldilocksE) : String :=
  s!"{e.c0.val} {e.c1.val} {e.c2.val}"

def parseNatList? : List String → Option (List Nat)
  | [] => some []
  | s :: rest => do
    let n ← parseNat? s
    let tail ← parseNatList? rest
    pure (n :: tail)

def parseIntList? : List String → Option (List Int)
  | [] => some []
  | s :: rest => do
    let x ← parseInt? s
    let tail ← parseIntList? rest
    pure (x :: tail)

def parseEList? : Nat → List String → Option (Array GoldilocksE × List String)
  | 0, rest => some (#[], rest)
  | k + 1, a :: b :: c :: rest => do
    let c0 ← parseNat? a
    let c1 ← parseNat? b
    let c2 ← parseNat? c
    let (arr, rem) ← parseEList? k rest
    pure (#[mkE c0 c1 c2] ++ arr, rem)
  | _ + 1, _ => none

structure TapSlotMeta where
  active : Bool
  layer  : Nat
  site   : Option TapSiteId
  rows   : Nat

def parseTapSlotMetaList? : Nat → List String → Option (Array TapSlotMeta × List String)
  | 0, rest => some (#[], rest)
  | k + 1, actS :: layS :: siteS :: rowsS :: rest => do
    let act ← parseNat? actS
    let lay ← parseNat? layS
    let siteN ← parseNat? siteS
    let rows ← parseNat? rowsS
    let (arr, rem) ← parseTapSlotMetaList? k rest
    pure (#[{ active := act != 0, layer := lay, site := parseTapSite? siteN, rows := rows }] ++ arr, rem)
  | _ + 1, _ => none

structure TapSlotData where
  active : Bool
  layer  : Nat
  site   : Option TapSiteId
  rows   : Nat
  coords : Array Int

def parseTapSlotDataList? (T : Nat) : Nat → List String → Option (Array TapSlotData × List String)
  | 0, rest => some (#[], rest)
  | k + 1, "0" :: rest => do
    let (arr, rem) ← parseTapSlotDataList? T k rest
    pure (#[{ active := false, layer := 0, site := none, rows := 0, coords := #[] }] ++ arr, rem)
  | k + 1, "1" :: layS :: siteS :: rowsS :: rest => do
    let lay ← parseNat? layS
    let siteN ← parseNat? siteS
    let rows ← parseNat? rowsS
    let nCoords := T * rows
    if rest.length < nCoords then none
    else do
      let cList ← parseIntList? (rest.take nCoords)
      let (arr, rem) ← parseTapSlotDataList? T k (rest.drop nCoords)
      pure (#[{ active := true, layer := lay, site := parseTapSite? siteN, rows := rows, coords := cList.toArray }] ++ arr, rem)
  | _ + 1, _ => none

def evalSteerSiteSlots? (targetLayer : Nat) (targetWriteSite : SteerWriteSite)
    (dim lt reqR reqE : Nat)
    (ztFn : Fin lt → GoldilocksE) (ew : Nat → GoldilocksE)
    (tapSlots : Array TapSlotData) :
    Nat → List String → GoldilocksE → Option (GoldilocksE × List String)
  | 0, rest, acc => some (acc, rest)
  | k + 1, "0" :: rest, acc =>
    evalSteerSiteSlots? targetLayer targetWriteSite dim lt reqR reqE ztFn ew tapSlots k rest acc
  | k + 1, "1" :: layS :: wsS :: rkS :: nnzS :: gmS :: flS :: stsS :: sriS :: tsS :: teS ::
      alS :: shS :: mwS :: muS :: thrS :: rest, acc => do
    let lay ← parseNat? layS
    let ws ← parseNat? wsS >>= parseWriteSite?
    let rk ← parseNat? rkS >>= parseSteerRepr?
    let nnz ← parseNat? nnzS
    let gm ← parseNat? gmS >>= parseGateMode?
    let fl ← parseNat? flS
    let sts ← parseNat? stsS
    let sri ← parseNat? sriS
    let ts ← parseNat? tsS
    let te ← parseNat? teS
    let al ← parseInt? alS
    let sh ← parseNat? shS
    let mw ← parseNat? mwS
    let mu ← parseNat? muS
    let thr ← parseInt? thrS
    let p : SteerSpecParams :=
      { version := 1, layer := lay, writeSite := ws, dim := dim, reprKind := rk, nnz := nnz,
        gateMode := gm, flags := fl, srcTapSlot := sts, srcRowIdx := sri,
        tStart := ts, tEnd := te, alpha := al, shift := sh, maxAbsW := mw, maxAbsU := mu,
        threshold := thr }
    let (uDense, sparseIdx, sparseVal, restAfter) ←
      match rk with
      | .dense =>
        if rest.length < dim then none
        else do
          let uList ← parseIntList? (rest.take dim)
          pure (uList.toArray, #[], #[], rest.drop dim)
      | .sparse =>
        if rest.length < 2 * nnz then none
        else do
          let idxList ← parseNatList? (rest.take nnz)
          let rem1 := rest.drop nnz
          let valList ← parseIntList? (rem1.take nnz)
          pure (#[], idxList.toArray, valList.toArray, rem1.drop nnz)
    let acc' ←
      if lay == targetLayer && ws == targetWriteSite then
        let T := 2 ^ lt
        let (tapRows, cArr) ←
          if gm.usesTap then
            match tapSlots[sts]? with
            | some td => if td.active then some (td.rows, td.coords) else none
            | none => none
          else
            some (0, #[])
        let w := steerEvalGates p T reqR reqE tapRows cArr
        let delta := steerEvalDelta p lt w uDense sparseIdx sparseVal ztFn ew
        pure (acc + delta)
      else
        pure acc
    evalSteerSiteSlots? targetLayer targetWriteSite dim lt reqR reqE ztFn ew tapSlots k restAfter acc'
  | _ + 1, _, _ => none

def handleLine (line : String) : String :=
  let parts := (line.trimAscii.toString.splitOn " ").filter (fun s => !s.isEmpty)
  match parts with
  | ["CAUSAL", tapLayerS, tapSiteS, steerLayerS, writeSiteS] =>
    match parseNat? tapLayerS, parseNat? tapSiteS >>= parseTapSite?,
          parseNat? steerLayerS, parseNat? writeSiteS >>= parseWriteSite? with
    | some tl, some ts, some sl, some ws =>
      if isCausal tl ts sl ws then "1" else "0"
    | _, _, _, _ => "0"
  | ["TAP_BOUNDS", siteDimS, seqLenS, rowsS, maxAbsVS, maxAbsWireS, reprKindS] =>
    match parseNat? siteDimS, parseNat? seqLenS, parseNat? rowsS,
          parseNat? maxAbsVS, parseNat? maxAbsWireS,
          parseNat? reprKindS >>= parseTapRepr? with
    | some sd, some sl, some r, some mv, some mw, some rk =>
      let p : TapSlotParams :=
        { siteDim := sd, seqLen := sl, rows := r,
          maxAbsV := mv, maxAbsWire := mw, reprKind := rk }
      if tapCheckBounds p then "1" else "0"
    | _, _, _, _, _, _ => "0"
  | ["STEER_CHECK", versionS, layerS, writeSiteS, dimS, reprKindS, nnzS, gateModeS, flagsS,
      srcTapSlotS, srcRowIdxS, tStartS, tEndS, alphaS, shiftS, maxAbsWS, maxAbsUS, thresholdS,
      numLayersS, modelDimS, seqLenS, activeTapsS, srcTapLayerS, srcTapSiteS, srcTapRowsS] =>
    match parseNat? versionS, parseNat? layerS, parseNat? writeSiteS >>= parseWriteSite?,
          parseNat? dimS, parseNat? reprKindS >>= parseSteerRepr?, parseNat? nnzS,
          parseNat? gateModeS >>= parseGateMode?, parseNat? flagsS,
          parseNat? srcTapSlotS, parseNat? srcRowIdxS, parseNat? tStartS, parseNat? tEndS,
          parseInt? alphaS, parseNat? shiftS, parseNat? maxAbsWS, parseNat? maxAbsUS,
          parseInt? thresholdS, parseNat? numLayersS, parseNat? modelDimS, parseNat? seqLenS,
          parseNat? activeTapsS, parseNat? srcTapLayerS, parseNat? srcTapSiteS >>= parseTapSite?,
          parseNat? srcTapRowsS with
    | some ver, some lay, some ws, some dim, some rk, some nnz, some gm, some fl,
      some sts, some sri, some ts, some te, some al, some sh, some mw, some mu,
      some thr, some nL, some mD, some sl, some aT, some sL, some sS, some sR =>
      let p : SteerSpecParams :=
        { version := ver, layer := lay, writeSite := ws, dim := dim, reprKind := rk, nnz := nnz,
          gateMode := gm, flags := fl, srcTapSlot := sts, srcRowIdx := sri,
          tStart := ts, tEnd := te, alpha := al, shift := sh, maxAbsW := mw, maxAbsU := mu,
          threshold := thr }
      if steerCheckSpec p nL mD sl aT sL sS sR then "1" else "0"
    | _, _, _, _, _, _, _, _, _, _, _, _, _, _, _, _, _, _, _, _, _, _, _, _ => "0"
  | "STEER_CAUSAL_SLOTS" :: steerLayerS :: writeSiteS :: gateModeS :: srcTapSlotS :: srcRowIdxS ::
      nSlotsS :: rest =>
    match parseNat? steerLayerS, parseNat? srcTapSlotS, parseNat? srcRowIdxS, parseNat? nSlotsS with
    | some sl, some sts, some sri, some nSlots =>
      match parseTapSlotMetaList? nSlots rest with
      | some (slots, []) =>
        match parseNat? writeSiteS >>= parseWriteSite?, parseNat? gateModeS >>= parseGateMode? with
        | some ws, some gm =>
          if !gm.usesTap then "1"
          else
            match slots[sts]? with
            | some slotMeta =>
              if !slotMeta.active then "0"
              else
                match slotMeta.site with
                | some ts =>
                  if sri < slotMeta.rows && isCausal slotMeta.layer ts sl ws then "1" else "0"
                | none => "0"
            | none => "0"
        | _, _ => "0"
      | _ => "ERR"
    | _, _, _, _ => "ERR"
  | "GATES" :: gateModeS :: flagsS :: srcRowIdxS :: tStartS :: tEndS :: alphaS :: shiftS ::
      maxAbsWS :: thresholdS :: seqLenS :: reqRS :: reqES :: tapRowsS :: rest =>
    match parseNat? gateModeS >>= parseGateMode?, parseNat? flagsS, parseNat? srcRowIdxS,
          parseNat? tStartS, parseNat? tEndS, parseInt? alphaS, parseNat? shiftS,
          parseNat? maxAbsWS, parseInt? thresholdS, parseNat? seqLenS, parseNat? reqRS,
          parseNat? reqES, parseNat? tapRowsS, parseIntList? rest with
    | some gm, some fl, some sri, some ts, some te, some al, some sh,
      some mw, some thr, some sl, some rr, some re, some tr, some cList =>
      let p : SteerSpecParams :=
        { version := 1, layer := 0, writeSite := .postFfn, dim := 4096, reprKind := .dense,
          nnz := 4096, gateMode := gm, flags := fl, srcTapSlot := 0, srcRowIdx := sri,
          tStart := ts, tEnd := te, alpha := al, shift := sh, maxAbsW := mw, maxAbsU := 1,
          threshold := thr }
      let ws := steerEvalGates p sl rr re tr cList.toArray
      String.intercalate " " (ws.toList.map toString)
    | _, _, _, _, _, _, _, _, _, _, _, _, _, _ => "ERR"
  | "SPARSE_IDX" :: siteDimS :: rest =>
    match parseNat? siteDimS, parseNatList? rest with
    | some sd, some idxs =>
      if tapCheckSparseIndices sd idxs.toArray then "1" else "0"
    | _, _ => "0"
  | "COORDS_RANGE" :: bMaxS :: rest =>
    match parseNat? bMaxS, parseIntList? rest with
    | some bm, some vals =>
      if tapCheckCoordsRange bm vals.toArray then "1" else "0"
    | _, _ => "0"
  | "TAP_FOLD_DENSE" :: rowsS :: siteDimS :: g0S :: g1S :: g2S :: rest =>
    match parseNat? rowsS, parseNat? siteDimS, parseNat? g0S, parseNat? g1S, parseNat? g2S,
          parseIntList? rest with
    | some rows, some sd, some g0, some g1, some g2, some vList =>
      let w := tapFoldWeightsDense rows sd vList.toArray (mkE g0 g1 g2)
      String.intercalate " " (w.toList.map fmtE)
    | _, _, _, _, _, _ => "ERR"
  | "TAP_FOLD_SPARSE" :: rowsS :: siteDimS :: g0S :: g1S :: g2S :: rest =>
    match parseNat? rowsS, parseNat? siteDimS, parseNat? g0S, parseNat? g1S, parseNat? g2S,
          parseNatList? rest with
    | some rows, some sd, some g0, some g1, some g2, some idxList =>
      let w := tapFoldWeightsSparse rows sd idxList.toArray (mkE g0 g1 g2)
      String.intercalate " " (w.toList.map fmtE)
    | _, _, _, _, _, _ => "ERR"
  | "TAP_EVAL_RHS" :: ltS :: rowsS :: g0S :: g1S :: g2S :: rest =>
    match parseNat? ltS, parseNat? rowsS, parseNat? g0S, parseNat? g1S, parseNat? g2S with
    | some lt, some rows, some g0, some g1, some g2 =>
      match parseEList? lt rest with
      | some (zArr, cRest) =>
        match parseIntList? cRest with
        | some cList =>
          let zFn : Fin lt → GoldilocksE := fun i => zArr.getD i.val 0
          fmtE (tapEvalRhs lt rows cList.toArray (mkE g0 g1 g2) zFn)
        | none => "ERR"
      | none => "ERR"
    | _, _, _, _, _ => "ERR"
  | "STEER_EVAL_DELTA" :: reprS :: dimS :: nnzS :: ltS :: lJS :: rest =>
    match parseNat? reprS >>= parseSteerRepr?, parseNat? dimS, parseNat? nnzS,
          parseNat? ltS, parseNat? lJS with
    | some rk, some dim, some nnz, some lt, some lJ =>
      match parseEList? lt rest with
      | some (ztArr, rest1) =>
        match parseEList? lJ rest1 with
        | some (zjArr, rest2) =>
          let T := 2 ^ lt
          match parseIntList? (rest2.take T) with
          | some wList =>
            let payload := rest2.drop T
            let ztFn : Fin lt → GoldilocksE := fun i => ztArr.getD i.val 0
            let zjFn : Fin lJ → GoldilocksE := fun i => zjArr.getD i.val 0
            let ew := steerEw lJ zjFn
            let p : SteerSpecParams :=
              { version := 1, layer := 0, writeSite := .postFfn, dim := dim, reprKind := rk,
                nnz := nnz, gateMode := .const, flags := 0, srcTapSlot := 0, srcRowIdx := 0,
                tStart := 0, tEnd := T, alpha := 0, shift := 0, maxAbsW := 1, maxAbsU := 1,
                threshold := 0 }
            match rk with
            | .dense =>
              match parseIntList? payload with
              | some uList => fmtE (steerEvalDelta p lt wList.toArray uList.toArray #[] #[] ztFn ew)
              | none => "ERR"
            | .sparse =>
              match parseNatList? (payload.take nnz), parseIntList? (payload.drop nnz) with
              | some idxList, some valList =>
                fmtE (steerEvalDelta p lt wList.toArray #[] idxList.toArray valList.toArray ztFn ew)
              | _, _ => "ERR"
          | none => "ERR"
        | none => "ERR"
      | none => "ERR"
    | _, _, _, _, _ => "ERR"
  | "STEER_SITE_DELTA" :: tLayerS :: tWriteSiteS :: dimS :: ltS :: lJS :: reqRS :: reqES :: rest =>
    match parseNat? tLayerS, parseNat? tWriteSiteS >>= parseWriteSite?,
          parseNat? dimS, parseNat? ltS, parseNat? lJS,
          parseNat? reqRS, parseNat? reqES with
    | some tLay, some tWs, some dim, some lt, some lJ, some reqR, some reqE =>
      match parseEList? lt rest with
      | some (ztArr, rest1) =>
        match parseEList? lJ rest1 with
        | some (zjArr, rest2) =>
          match rest2 with
          | nTapS :: rest3 =>
            match parseNat? nTapS with
            | some nTap =>
              let T := 2 ^ lt
              match parseTapSlotDataList? T nTap rest3 with
              | some (tapSlots, rest4) =>
                match rest4 with
                | nSteerS :: rest5 =>
                  match parseNat? nSteerS with
                  | some nSteer =>
                    let ztFn : Fin lt → GoldilocksE := fun i => ztArr.getD i.val 0
                    let zjFn : Fin lJ → GoldilocksE := fun i => zjArr.getD i.val 0
                    let ew := steerEw lJ zjFn
                    match evalSteerSiteSlots? tLay tWs dim lt reqR reqE ztFn ew tapSlots nSteer rest5 0 with
                    | some (total, []) => fmtE total
                    | _ => "ERR"
                  | none => "ERR"
                | [] => "ERR"
              | none => "ERR"
            | none => "ERR"
          | [] => "ERR"
        | none => "ERR"
      | none => "ERR"
    | _, _, _, _, _, _, _ => "ERR"
  | _ => "ERR"

def runFile (path : System.FilePath) : IO Unit := do
  let content ← IO.FS.readFile path
  for line in content.splitOn "\n" do
    let t := line.trimAscii.toString
    if !t.isEmpty then
      IO.println (handleLine t)
