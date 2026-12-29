use super::AJKernelData;
use ndarray::Array2;
use rayon::prelude::*;

const HYPOT_SAFE_MIN: f64 = 1e-140;
const HYPOT_SAFE_MAX: f64 = 1e140;

#[inline(always)]
fn safe_square_arg(v: f64) -> bool {
    v == 0.0 || (HYPOT_SAFE_MIN..=HYPOT_SAFE_MAX).contains(&v.abs())
}

#[inline(always)]
fn fast_hypot(a: f64, b: f64) -> f64 {
    let m = a.abs().max(b.abs());
    if (HYPOT_SAFE_MIN..=HYPOT_SAFE_MAX).contains(&m) {
        a.mul_add(a, b * b).sqrt()
    } else if m == 0.0 {
        0.0
    } else {
        a.hypot(b)
    }
}

#[inline]
fn fast_hypot_weighted_2(a: f64, b: f64, rsq: f64, rn: f64, term: f64) -> f64 {
    if rsq <= 1e140 && safe_square_arg(a) && safe_square_arg(b) && safe_square_arg(term) {
        let sum = a * a + b * b + rsq * (term * term);
        if sum <= 1e280 {
            return sum.sqrt();
        }
    }
    fast_hypot(fast_hypot(a, b), rn * term)
}

#[derive(Clone, Copy)]
struct Moments<const N: usize> {
    factor: [[f64; N]; N],
}

impl<const N: usize> Default for Moments<N> {
    fn default() -> Self {
        Self {
            factor: [[0.0; N]; N],
        }
    }
}

impl<const N: usize> Moments<N> {
    #[inline]
    fn add(&mut self, mut row: [f64; N]) {
        for col in 0..N {
            let r = row[col];
            if r == 0.0 {
                continue;
            }
            let old = self.factor[col][col];
            if col + 1 == N {
                self.factor[col][col] = if old == 0.0 {
                    r.abs()
                } else {
                    fast_hypot(old, r)
                };
                break;
            }
            if old == 0.0 {
                let sign = if r >= 0.0 { 1.0 } else { -1.0 };
                self.factor[col][col] = r.abs();
                for (f_slot, r_slot) in self.factor[col][col + 1..]
                    .iter_mut()
                    .zip(&mut row[col + 1..])
                {
                    let before = *f_slot;
                    *f_slot = sign * *r_slot;
                    *r_slot = -sign * before;
                }
                continue;
            }
            let norm = fast_hypot(old, r);
            let inv = 1.0 / norm;
            let (cosine, sine) = (old * inv, r * inv);
            self.factor[col][col] = norm;
            for (f_slot, r_slot) in self.factor[col][col + 1..]
                .iter_mut()
                .zip(&mut row[col + 1..])
            {
                let (before, val) = (*f_slot, *r_slot);
                *f_slot = cosine * before + sine * val;
                *r_slot = cosine * val - sine * before;
            }
        }
    }

    #[inline]
    fn norm(&self, col: usize) -> f64 {
        match col {
            0 => self.factor[0][0],
            1 => fast_hypot(self.factor[0][1], self.factor[1][1]),
            2 => {
                let (a, b, c) = (self.factor[0][2], self.factor[1][2], self.factor[2][2]);
                let m = a.abs().max(b.abs()).max(c.abs());
                if m == 0.0 {
                    0.0
                } else if (HYPOT_SAFE_MIN..=HYPOT_SAFE_MAX).contains(&m) {
                    (a * a + b * b + c * c).sqrt()
                } else {
                    a.hypot(b).hypot(c)
                }
            }
            _ => (0..=col).fold(0.0_f64, |norm, row| fast_hypot(norm, self.factor[row][col])),
        }
    }
}

pub(super) struct Estimates {
    pub pstate: Array2<f64>,
    pub cumhaz: Array2<f64>,
    pub std_err: Array2<f64>,
    pub std_chaz: Array2<f64>,
    pub std_auc: Array2<f64>,
}

struct Influence {
    probability: Vec<f64>,
    area: Vec<f64>,
    hazard: Vec<f64>,
    source: Moments<2>,
    targets: Vec<Moments<3>>,
    hazard_norm: Vec<f64>,
    hazard_sq: Vec<f64>,
    hazard_use_sq: Vec<bool>,
}

#[inline]
fn safe_variance_norm(norm: f64) -> bool {
    norm == 0.0 || (norm >= f64::MIN_POSITIVE.sqrt() && norm <= f64::MAX.sqrt())
}

#[inline(always)]
fn safe_variance_sq(sq: f64) -> bool {
    sq == 0.0 || (f64::MIN_POSITIVE..=f64::MAX).contains(&sq)
}

impl Influence {
    fn new(states: usize, hazards: usize, track_targets: bool) -> Self {
        Self {
            probability: vec![0.0; states],
            area: vec![0.0; states],
            hazard: vec![0.0; hazards],
            source: Moments::default(),
            targets: if track_targets {
                vec![Moments::default(); states]
            } else {
                Vec::new()
            },
            hazard_norm: vec![0.0; hazards],
            hazard_sq: vec![0.0; hazards],
            hazard_use_sq: vec![true; hazards],
        }
    }

    #[inline]
    fn integrate(&mut self, delta: f64, origin: usize) {
        self.source.factor[0][1] += delta * self.source.factor[0][0];
        for state in 0..self.probability.len() {
            self.area[state] += delta * self.probability[state];
            if !self.targets.is_empty() && state != origin {
                let factor = &mut self.targets[state].factor;
                factor[0][2] += delta * factor[0][1];
                factor[1][2] += delta * factor[1][1];
            }
        }
    }

    #[inline]
    fn transition(&mut self, change: &[f64], origin: usize) {
        let multiplier = 1.0 + change[origin];
        self.source.factor[0][0] *= multiplier;
        let before = self.probability[origin];
        for (state, &increment) in change.iter().enumerate() {
            if !self.targets.is_empty() && state != origin {
                let factor = &mut self.targets[state].factor;
                factor[0][1] += increment * factor[0][0];
                factor[0][0] *= multiplier;
            }
            self.probability[state] += before * increment;
        }
    }

    #[inline]
    fn add_hazard_value(&mut self, hazard: usize, value: f64) {
        if value == 0.0 {
            return;
        }
        if self.hazard_use_sq[hazard] {
            if safe_square_arg(value) {
                let next_sq = self.hazard_sq[hazard] + value * value;
                if next_sq <= 1e280 {
                    self.hazard_sq[hazard] = next_sq;
                    return;
                }
            }
            self.hazard_norm[hazard] = self.hazard_sq[hazard].sqrt();
            self.hazard_use_sq[hazard] = false;
        }
        self.hazard_norm[hazard] = fast_hypot(self.hazard_norm[hazard], value);
    }

    #[inline]
    fn hazard_se(&self, hazard: usize, risk_sq: f64, risk_norm: f64) -> f64 {
        let term = self.hazard[hazard];
        if self.hazard_use_sq[hazard] {
            if term == 0.0 {
                return self.hazard_sq[hazard].sqrt();
            }
            if safe_square_arg(term) && risk_sq <= 1e140 {
                let prod = risk_sq * (term * term);
                if prod <= 1e280 {
                    return (self.hazard_sq[hazard] + prod).sqrt();
                }
            }
            return fast_hypot(self.hazard_sq[hazard].sqrt(), risk_norm * term);
        }
        fast_hypot(self.hazard_norm[hazard], risk_norm * term)
    }

    #[inline]
    fn exit(
        &mut self,
        d: &AJKernelData<'_>,
        row: usize,
        origin: usize,
        inv_scale: f64,
        event_derivative: f64,
        hazard_derivative: f64,
    ) {
        let weight = d.wt(row) * inv_scale;
        let destination = d.state[row].checked_sub(1);
        let event = destination.is_some_and(|state| state != origin);
        let source =
            weight * (self.probability[origin] - if event { event_derivative } else { 0.0 });
        self.source.add([source, weight * self.area[origin]]);
        if !self.targets.is_empty() {
            for state in 0..self.probability.len() {
                if state != origin {
                    let probability = weight
                        * (self.probability[state]
                            + if event && destination == Some(state) {
                                event_derivative
                            } else {
                                0.0
                            });
                    self.targets[state].add([source, probability, weight * self.area[state]]);
                }
            }
        }
        let event_hazard = destination.and_then(|state| d.hindx[[origin, state]]);
        for hazard in 0..self.hazard.len() {
            let value = weight
                * (self.hazard[hazard]
                    + if event_hazard == Some(hazard) {
                        hazard_derivative
                    } else {
                        0.0
                    });
            self.add_hazard_value(hazard, value);
        }
    }
}

#[allow(clippy::large_enum_variant)]
enum TwoStateOutcome {
    Done(Estimates),
    FallbackQr,
    Invalid,
}

pub(super) fn estimates(
    d: &AJKernelData<'_>,
    risk: &Array2<f64>,
    transitions: &Array2<f64>,
) -> Option<Estimates> {
    if !d.right || d.sefit != 1 || d.ngrp != d.sort2.len() || d.i0.iter().any(|&v| v != 0.0) {
        return None;
    }
    if !d.t0.is_finite()
        || d.utime.first().is_some_and(|time| !time.is_finite())
        || d.utime.last().is_some_and(|time| !time.is_finite())
    {
        return None;
    }
    let origin = d.cstate(*d.sort2.first()?);
    let first_time = d.utime.first().copied().unwrap_or(f64::INFINITY);

    let mut scale = if d.wt.is_empty() { 1.0_f64 } else { 0.0_f64 };
    let mut all_unit_weights = d.wt.is_empty();
    let mut only_dest: Option<usize> = None;
    let mut multiple_dests = false;
    for &row in d.sort2 {
        if d.cstate(row) != origin {
            return None;
        }
        let w = d.wt(row);
        if w != 1.0 {
            all_unit_weights = false;
        }
        if w > scale {
            scale = w;
        }
        if !multiple_dests
            && w > 0.0
            && d.time2[row] >= first_time
            && let Some(dest) = d.state[row].checked_sub(1)
            && dest != origin
        {
            match only_dest {
                None => only_dest = Some(dest),
                Some(prev) if prev != dest => multiple_dests = true,
                _ => {}
            }
        }
    }
    if scale == 0.0 || !scale.is_finite() {
        return None;
    }
    let only_destination = if multiple_dests { None } else { only_dest };

    // Fast scalar-register Gram path for 2-state, 1-hazard, unit-weight right-censored AJ.
    if all_unit_weights
        && d.p0.len() == 2
        && d.trmat.len() == 1
        && let Some(dest) = only_destination
        && dest == 1 - origin
        && d.trmat[0] == (origin, dest)
    {
        match estimates_two_state_unit(d, risk, transitions, origin, dest) {
            TwoStateOutcome::Done(est) => return Some(est),
            TwoStateOutcome::Invalid => return None,
            TwoStateOutcome::FallbackQr => {}
        }
    }

    estimates_general(
        d,
        risk,
        transitions,
        origin,
        scale,
        all_unit_weights,
        only_destination,
    )
}

fn estimates_general(
    d: &AJKernelData<'_>,
    risk: &Array2<f64>,
    transitions: &Array2<f64>,
    origin: usize,
    scale: f64,
    all_unit_weights: bool,
    only_destination: Option<usize>,
) -> Option<Estimates> {
    let inv_scale = 1.0 / scale;
    let states = d.p0.len();
    let hazards = d.trmat.len();
    let times = d.utime.len();
    let nused = d.sort2.len();

    let (risk_norm, risk_sq_vec) = if all_unit_weights {
        (Vec::new(), Vec::new())
    } else {
        let mut rn = vec![0.0_f64; nused + 1];
        let mut rsq = vec![0.0_f64; nused + 1];
        let mut use_sq = true;
        let mut sq_acc = 0.0_f64;
        for position in (0..nused).rev() {
            let weight = d.wt(d.sort2[position]);
            let normalized = weight * inv_scale;
            if weight > 0.0 && normalized == 0.0 {
                return None;
            }
            if use_sq && (normalized == 0.0 || normalized >= HYPOT_SAFE_MIN) {
                let next_sq = sq_acc + normalized * normalized;
                if next_sq <= 1e280 {
                    sq_acc = next_sq;
                    rsq[position] = sq_acc;
                    rn[position] = sq_acc.sqrt();
                    continue;
                }
            }
            use_sq = false;
            rn[position] = rn[position + 1].hypot(normalized);
            rsq[position] = f64::INFINITY;
        }
        (rn, rsq)
    };

    let mut result = Estimates {
        pstate: Array2::zeros((times, states)),
        cumhaz: Array2::zeros((times, hazards)),
        std_err: Array2::zeros((times, states)),
        std_chaz: Array2::zeros((times, hazards)),
        std_auc: Array2::zeros((times, states)),
    };
    let mut influence = Influence::new(states, hazards, only_destination.is_none());
    let mut probability = d.p0.to_vec();
    let mut before = vec![0.0; states];
    let mut cumulative = vec![0.0; hazards];
    let mut change = vec![0.0; states];
    let mut position = 0;

    let pstate_slice = result.pstate.as_slice_mut().expect("standard layout");
    let cumhaz_slice = result.cumhaz.as_slice_mut().expect("standard layout");
    let std_err_slice = result.std_err.as_slice_mut().expect("standard layout");
    let std_chaz_slice = result.std_chaz.as_slice_mut().expect("standard layout");
    let std_auc_slice = result.std_auc.as_slice_mut().expect("standard layout");

    for (time_index, &time) in d.utime.iter().enumerate() {
        while position < nused && d.time2[d.sort2[position]] < time {
            influence.exit(d, d.sort2[position], origin, inv_scale, 0.0, 0.0);
            position += 1;
        }
        let delta = time
            - if time_index == 0 {
                d.t0
            } else {
                d.utime[time_index - 1]
            };
        influence.integrate(delta, origin);
        let start = position;
        let mut end = position;
        while end < nused && d.time2[d.sort2[end]] <= time {
            end += 1;
        }
        let denominator = risk[[time_index, origin]];
        let event = d.sort2[position..end].iter().any(|&row| d.state[row] > 0);
        if !denominator.is_finite() || (event && denominator <= 0.0) {
            return None;
        }
        let inverse = if event { scale / denominator } else { 0.0 };
        if !inverse.is_finite() {
            return None;
        }
        change.fill(0.0);
        if event {
            for &row in &d.sort2[position..end] {
                if let Some(destination) = d.state[row].checked_sub(1)
                    && destination != origin
                {
                    let hazard = d.wt(row) / denominator;
                    change[origin] -= hazard;
                    change[destination] += hazard;
                }
            }
            influence.transition(&change, origin);
            for (hazard, &(from, to)) in d.trmat.iter().enumerate() {
                let events = transitions[[time_index, hazard]];
                if events > 0.0 {
                    let r_from = risk[[time_index, from]];
                    let increment = events / r_from;
                    if !(increment / r_from).is_finite() {
                        return None;
                    }
                    let derivative = increment * inverse;
                    influence.hazard[hazard] -= derivative;
                    if from != to {
                        let term = probability[from] * derivative;
                        influence.probability[from] += term;
                        influence.probability[to] -= term;
                    }
                }
            }
        }
        let event_derivative = probability[origin] * inverse;
        if !event_derivative.is_finite()
            || influence
                .probability
                .iter()
                .chain(&influence.area)
                .chain(&influence.hazard)
                .any(|value| !value.is_finite())
        {
            return None;
        }
        for &row in &d.sort2[position..end] {
            influence.exit(d, row, origin, inv_scale, event_derivative, inverse);
        }
        position = end;
        before.copy_from_slice(&probability);

        let (rn_pos, rsq_pos) = if all_unit_weights {
            let rem = (nused - position) as f64;
            (rem.sqrt(), rem)
        } else {
            (risk_norm[position], risk_sq_vec[position])
        };

        let haz_row = time_index * hazards;
        for (hazard, &(from, to)) in d.trmat.iter().enumerate() {
            let events = transitions[[time_index, hazard]];
            if events > 0.0 {
                let increment = events / risk[[time_index, from]];
                cumulative[hazard] += increment;
                probability[from] -= before[from] * increment;
                probability[to] += before[from] * increment;
            }
            let se = influence.hazard_se(hazard, rsq_pos, rn_pos);
            if !safe_variance_norm(se) {
                return None;
            }
            cumhaz_slice[haz_row + hazard] = cumulative[hazard];
            std_chaz_slice[haz_row + hazard] = se;
        }

        let state_row = time_index * states;
        if let Some(destination) = only_destination {
            let f = &influence.source.factor;
            let se =
                fast_hypot_weighted_2(f[0][0], 0.0, rsq_pos, rn_pos, influence.probability[origin]);
            let area_se =
                fast_hypot_weighted_2(f[0][1], f[1][1], rsq_pos, rn_pos, influence.area[origin]);
            if !safe_variance_norm(se) || !safe_variance_norm(area_se) {
                return None;
            }
            pstate_slice[state_row..state_row + states].copy_from_slice(&probability);
            std_err_slice[state_row + origin] = se;
            std_auc_slice[state_row + origin] = area_se;
            std_err_slice[state_row + destination] = se;
            std_auc_slice[state_row + destination] = area_se;
        } else {
            for (state, &estimate) in probability.iter().enumerate() {
                let (probability_norm, area_norm) = if state == origin {
                    (influence.source.norm(0), influence.source.norm(1))
                } else {
                    (
                        influence.targets[state].norm(1),
                        influence.targets[state].norm(2),
                    )
                };
                let se = fast_hypot(probability_norm, rn_pos * influence.probability[state]);
                let area_se = fast_hypot(area_norm, rn_pos * influence.area[state]);
                if !safe_variance_norm(se) || !safe_variance_norm(area_se) {
                    return None;
                }
                pstate_slice[state_row + state] = estimate;
                std_err_slice[state_row + state] = se;
                std_auc_slice[state_row + state] = area_se;
            }
        }
        if change[origin] == -1.0 {
            let mut squared = 0.0;
            for &row in &d.sort2[start..] {
                let mut value = 0.0;
                if d.time2[row] == time && d.state[row] > 0 && d.state[row] - 1 != origin {
                    value -= d.wt(row) * before[origin] / denominator;
                }
                if d.wt(row) > 0.0 {
                    for (hazard, &(from, to)) in d.trmat.iter().enumerate() {
                        let events = transitions[[time_index, hazard]];
                        if from == origin && to != origin && events > 0.0 {
                            value +=
                                d.wt(row) * before[origin] * ((events / denominator) / denominator);
                        }
                    }
                }
                squared += value * value;
            }
            if (squared == 0.0) != (std_err_slice[state_row + origin] == 0.0) {
                return None;
            }
        }
    }
    Some(result)
}

fn sqrt_pairs_in_place(slice: &mut [f64], par_chunk: Option<usize>) {
    let apply = |s: &mut [f64]| {
        for pair in s.chunks_exact_mut(2) {
            let r = pair[0].sqrt();
            pair[0] = r;
            pair[1] = r;
        }
    };
    if let Some(chunk) = par_chunk {
        slice.par_chunks_mut(chunk * 2).for_each(apply);
    } else {
        apply(slice);
    }
}

fn estimates_two_state_unit(
    d: &AJKernelData<'_>,
    risk: &Array2<f64>,
    transitions: &Array2<f64>,
    origin: usize,
    dest: usize,
) -> TwoStateOutcome {
    let mut p_orig = d.p0[origin];
    if p_orig != 0.0 && !(1e-100..=1e100).contains(&p_orig.abs()) {
        return TwoStateOutcome::FallbackQr;
    }
    let times = d.utime.len();
    let nused = d.sort2.len();
    let (risk_cols, trans_cols) = (risk.ncols(), transitions.ncols());
    let risk_slice = risk.as_slice().expect("standard layout");
    let trans_slice = transitions.as_slice().expect("standard layout");

    let mut result = Estimates {
        pstate: Array2::zeros((times, 2)),
        cumhaz: Array2::zeros((times, 1)),
        std_err: Array2::zeros((times, 2)),
        std_chaz: Array2::zeros((times, 1)),
        std_auc: Array2::zeros((times, 2)),
    };
    let pstate_slice = result.pstate.as_slice_mut().expect("standard layout");
    let cumhaz_slice = result.cumhaz.as_slice_mut().expect("standard layout");
    let std_err_slice = result.std_err.as_slice_mut().expect("standard layout");
    let std_chaz_slice = result.std_chaz.as_slice_mut().expect("standard layout");
    let std_auc_slice = result.std_auc.as_slice_mut().expect("standard layout");

    let mut p_dest = d.p0[dest];
    let (mut chaz, mut inf_p, mut inf_a, mut inf_h) = (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);
    let (mut g00, mut g01, mut g11, mut haz_sq) = (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);

    let dest_code = dest + 1;
    let (time2, state, sort2) = (d.time2, d.state, d.sort2);
    let mut position = 0usize;
    let mut prev_time = d.t0;

    for (time_index, &time) in d.utime.iter().enumerate() {
        if position < nused && time2[sort2[position]] < time {
            if !safe_square_arg(inf_p) || !safe_square_arg(inf_a) || !safe_square_arg(inf_h) {
                return TwoStateOutcome::FallbackQr;
            }
            let start_pos = position;
            while position < nused && time2[sort2[position]] < time {
                position += 1;
            }
            let c = (position - start_pos) as f64;
            g00 += c * (inf_p * inf_p);
            g01 += c * (inf_p * inf_a);
            g11 += c * (inf_a * inf_a);
            haz_sq += c * (inf_h * inf_h);
        }

        let delta = time - prev_time;
        prev_time = time;
        let d_g00 = delta * g00;
        let g11_next = g11 + delta * (2.0 * g01 + d_g00);
        let g11_scale = g11 + delta * d_g00;
        if !g11_next.is_finite()
            || g11_next < 0.0
            || (g11_scale > 0.0 && g11_next < 1e-2 * g11_scale)
        {
            return TwoStateOutcome::FallbackQr;
        }
        g11 = g11_next;
        g01 += d_g00;
        inf_a += delta * inf_p;

        let start = position;
        let mut end = position;
        while end < nused && time2[sort2[end]] <= time {
            end += 1;
        }

        let denominator = risk_slice[time_index * risk_cols + origin];
        let events = trans_slice[time_index * trans_cols];
        let has_event = events > 0.0;
        if !denominator.is_finite() || (has_event && denominator <= 0.0) {
            return TwoStateOutcome::Invalid;
        }
        let inverse = if has_event { 1.0 / denominator } else { 0.0 };
        if !inverse.is_finite() {
            return TwoStateOutcome::Invalid;
        }

        let mut increment = 0.0_f64;
        if has_event {
            increment = events * inverse;
            if !(increment * inverse).is_finite() {
                return TwoStateOutcome::Invalid;
            }
            let multiplier = 1.0 - increment;
            g00 *= multiplier * multiplier;
            g01 *= multiplier;
            inf_p *= multiplier;
            let derivative = increment * inverse;
            inf_h -= derivative;
            inf_p += p_orig * derivative;
        }
        let event_derivative = p_orig * inverse;
        if !event_derivative.is_finite()
            || !inf_p.is_finite()
            || !inf_a.is_finite()
            || !inf_h.is_finite()
        {
            return TwoStateOutcome::Invalid;
        }
        if !safe_square_arg(inf_p) || !safe_square_arg(inf_a) || !safe_square_arg(inf_h) {
            return TwoStateOutcome::FallbackQr;
        }

        let n_ce = (end - position) as f64 - events;
        if has_event {
            let (s_ev, h_ev) = (inf_p - event_derivative, inf_h + inverse);
            if !safe_square_arg(s_ev) || !safe_square_arg(h_ev) {
                return TwoStateOutcome::FallbackQr;
            }
            g00 = events.mul_add(s_ev * s_ev, g00);
            g01 = events.mul_add(s_ev * inf_a, g01);
            g11 = events.mul_add(inf_a * inf_a, g11);
            haz_sq = events.mul_add(h_ev * h_ev, haz_sq);
        }
        if n_ce > 0.0 {
            g00 = n_ce.mul_add(inf_p * inf_p, g00);
            g01 = n_ce.mul_add(inf_p * inf_a, g01);
            g11 = n_ce.mul_add(inf_a * inf_a, g11);
            haz_sq = n_ce.mul_add(inf_h * inf_h, haz_sq);
        }
        position = end;

        if g00 > 1e280
            || g11 > 1e280
            || haz_sq > 1e280
            || (g00 > 0.0 && g00 < 1e-280)
            || (g11 > 0.0 && g11 < 1e-280)
            || (haz_sq > 0.0 && haz_sq < 1e-280)
        {
            return TwoStateOutcome::FallbackQr;
        }

        let before_orig = p_orig;
        if has_event {
            chaz += increment;
            let move_p = before_orig * increment;
            p_orig -= move_p;
            p_dest += move_p;
        }

        let rsq_pos = (nused - position) as f64;
        let h_se_sq = rsq_pos.mul_add(inf_h * inf_h, haz_sq);
        let se_sq = rsq_pos.mul_add(inf_p * inf_p, g00);
        let area_se_sq = rsq_pos.mul_add(inf_a * inf_a, g11);
        if h_se_sq > 1e280
            || se_sq > 1e280
            || area_se_sq > 1e280
            || !safe_variance_sq(h_se_sq)
            || !safe_variance_sq(se_sq)
            || !safe_variance_sq(area_se_sq)
        {
            return TwoStateOutcome::FallbackQr;
        }

        cumhaz_slice[time_index] = chaz;
        std_chaz_slice[time_index] = h_se_sq;
        let base = time_index * 2;
        pstate_slice[base + origin] = p_orig;
        pstate_slice[base + dest] = p_dest;
        std_err_slice[base] = se_sq;
        std_auc_slice[base] = area_se_sq;

        if has_event && increment == 1.0 {
            let scaled = (events / denominator) / denominator;
            let mut squared = 0.0;
            for &row in &sort2[start..] {
                let mut value = before_orig * scaled;
                if time2[row] == time && state[row] == dest_code {
                    value -= before_orig / denominator;
                }
                squared += value * value;
            }
            if (squared == 0.0) != (se_sq == 0.0) {
                return TwoStateOutcome::Invalid;
            }
        }
    }

    let par_chunk = (times >= 16_384 && rayon::current_num_threads() > 1)
        .then(|| (times / (rayon::current_num_threads() * 2)).max(4096));
    if let Some(chunk) = par_chunk {
        rayon::join(
            || {
                std_chaz_slice
                    .par_chunks_mut(chunk)
                    .for_each(|c| c.iter_mut().for_each(|v| *v = v.sqrt()));
            },
            || {
                rayon::join(
                    || sqrt_pairs_in_place(std_err_slice, Some(chunk)),
                    || sqrt_pairs_in_place(std_auc_slice, Some(chunk)),
                );
            },
        );
    } else {
        std_chaz_slice.iter_mut().for_each(|v| *v = v.sqrt());
        sqrt_pairs_in_place(std_err_slice, None);
        sqrt_pairs_in_place(std_auc_slice, None);
    }

    TwoStateOutcome::Done(result)
}

#[cfg(test)]
mod tests {
    use super::{AJKernelData, Influence, Moments, estimates, estimates_general};
    use ndarray::Array2;

    fn assert_close(actual: f64, expected: f64) {
        let tolerance = 2e-13 * expected.abs().max(1.0);
        assert!(
            (actual - expected).abs() <= tolerance,
            "{actual:.17e} differs from {expected:.17e}"
        );
    }

    fn assert_gram<const N: usize>(moments: &Moments<N>, rows: &[[f64; N]], scale: f64) {
        for first in 0..N {
            let expected_norm = rows
                .iter()
                .fold(0.0_f64, |norm, row| norm.hypot(row[first]));
            assert_close(moments.norm(first) / scale, expected_norm / scale);
            for second in 0..N {
                let expected: f64 = rows
                    .iter()
                    .map(|row| (row[first] / scale) * (row[second] / scale))
                    .sum();
                let actual: f64 = (0..N)
                    .map(|row| {
                        (moments.factor[row][first] / scale) * (moments.factor[row][second] / scale)
                    })
                    .sum();
                assert_close(actual, expected);
                if second < first {
                    assert_eq!(moments.factor[first][second], 0.0);
                }
            }
        }
    }

    #[test]
    fn qr_preserves_dependent_rows_and_zero_leading_pivots() {
        let rows = [
            [0.0, 3.0, -6.0],
            [0.0, -1.0, 2.0],
            [0.0, 0.0, 0.0],
            [2.0, -4.0, 1.0],
            [-4.0, 8.0, -2.0],
            [0.0, 2.0, 1.0],
        ];
        let mut moments = Moments::<3>::default();
        for (index, &row) in rows.iter().enumerate() {
            moments.add(row);
            assert_gram(&moments, &rows[..=index], 1.0);
        }
    }

    #[test]
    fn qr_norms_remain_finite_when_explicit_squares_do_not() {
        let unscaled = [[3.0, -4.0, 0.0], [-2.0, 0.0, 5.0], [0.0, 1.0, -2.0]];
        for scale in [1e-200, 1e200] {
            let rows = unscaled.map(|row| row.map(|value| value * scale));
            let mut moments = Moments::<3>::default();
            for row in rows {
                moments.add(row);
            }
            assert_gram(&moments, &rows, scale);
            assert!((0..3).all(|column| moments.norm(column).is_finite()));
        }
    }

    fn assert_departed(
        influence: &Influence,
        probabilities: &[[f64; 4]],
        areas: &[[f64; 4]],
        origin: usize,
    ) {
        let source: Vec<[f64; 2]> = probabilities
            .iter()
            .zip(areas)
            .map(|(probability, area)| [probability[origin], area[origin]])
            .collect();
        assert_gram(&influence.source, &source, 1.0);
        for state in 0..4 {
            if state != origin {
                let target: Vec<[f64; 3]> = probabilities
                    .iter()
                    .zip(areas)
                    .map(|(probability, area)| {
                        [probability[origin], probability[state], area[state]]
                    })
                    .collect();
                assert_gram(&influence.targets[state], &target, 1.0);
            }
        }
    }

    #[test]
    fn departed_factors_match_rowwise_area_and_probability_transforms() {
        let origin = 1;
        let mut probabilities = vec![
            [-0.3, 0.5, -0.2, 0.0],
            [0.8, -0.5, -0.3, 0.0],
            [0.1, 0.0, -0.1, 0.0],
        ];
        let mut areas = vec![
            [1.0, -1.25, 0.25, 0.0],
            [-0.4, 0.2, 0.2, 0.0],
            [2.0, 0.0, -2.0, 0.0],
        ];
        let mut influence = Influence::new(4, 0, true);
        influence.probability = vec![0.25, -0.75, 0.5, 0.0];
        influence.area = vec![-2.0, 0.5, 1.5, 0.0];
        let mut active_probability = influence.probability.clone();
        let mut active_area = influence.area.clone();
        for (probability, area) in probabilities.iter().zip(&areas) {
            influence.source.add([probability[origin], area[origin]]);
            for state in 0..4 {
                if state != origin {
                    influence.targets[state].add([
                        probability[origin],
                        probability[state],
                        area[state],
                    ]);
                }
            }
        }
        assert_departed(&influence, &probabilities, &areas, origin);

        for (delta, change) in [
            (2.75, [0.2, -0.7, 0.5, 0.0]),
            (0.125, [0.25, -1.0, 0.75, 0.0]),
        ] {
            for (probability, area) in probabilities.iter().zip(&mut areas) {
                for state in 0..4 {
                    area[state] += delta * probability[state];
                }
            }
            for state in 0..4 {
                active_area[state] += delta * active_probability[state];
            }
            influence.integrate(delta, origin);
            assert_departed(&influence, &probabilities, &areas, origin);
            for (actual, expected) in influence.area.iter().zip(&active_area) {
                assert_close(*actual, *expected);
            }

            for probability in &mut probabilities {
                let source = probability[origin];
                for state in 0..4 {
                    probability[state] += source * change[state];
                }
            }
            let source = active_probability[origin];
            for state in 0..4 {
                active_probability[state] += source * change[state];
            }
            influence.transition(&change, origin);
            assert_departed(&influence, &probabilities, &areas, origin);
            for (actual, expected) in influence.probability.iter().zip(&active_probability) {
                assert_close(*actual, *expected);
            }
        }
        assert_eq!(influence.source.norm(0), 0.0);

        let probability = [-0.4, 0.0, 0.4, 0.0];
        let area = [0.75, -0.25, -0.5, 0.0];
        influence.source.add([probability[origin], area[origin]]);
        for state in 0..4 {
            if state != origin {
                influence.targets[state].add([
                    probability[origin],
                    probability[state],
                    area[state],
                ]);
            }
        }
        probabilities.push(probability);
        areas.push(area);
        assert_departed(&influence, &probabilities, &areas, origin);
    }

    fn make_two_state_kernel<'a>(
        time2: &'a [f64],
        state: &'a [usize],
        sort2: &'a [usize],
        utime: &'a [f64],
        p0: &'a [f64],
        i0: &'a Array2<f64>,
        hindx: &'a Array2<Option<usize>>,
        trmat: &'a [(usize, usize)],
    ) -> AJKernelData<'a> {
        AJKernelData {
            right: true,
            addcounts: false,
            dummy_time1: 0.0,
            time1: &[],
            time2,
            state,
            sort1: &[],
            sort2,
            utime,
            cstate: &[],
            default_cstate: 0,
            wt: &[],
            grp: &[],
            ngrp: sort2.len(),
            p0,
            i0,
            sefit: 1,
            entry: false,
            position: &[],
            hindx,
            trmat,
            t0: 0.0,
        }
    }

    #[test]
    fn two_state_unit_gram_and_underflow_fallback_match_qr() {
        let mut hindx = Array2::<Option<usize>>::from_elem((2, 2), None);
        hindx[[0, 1]] = Some(0);
        let trmat = [(0usize, 1usize)];
        let i0 = Array2::<f64>::zeros((0, 2));

        // Large grid: Gram path matches general QR path.
        let n = 20_000;
        let time2: Vec<f64> = (0..n).map(|i| ((i / 2) + 1) as f64).collect();
        let state: Vec<usize> = (0..n).map(|i| if i % 4 == 0 { 2 } else { 0 }).collect();
        let sort2: Vec<usize> = (0..n).collect();
        let utime: Vec<f64> = (1..=(n / 2)).map(|t| t as f64).collect();
        let mut risk = Array2::<f64>::zeros((utime.len(), 2));
        let mut transitions = Array2::<f64>::zeros((utime.len(), 1));
        for i in 0..utime.len() {
            risk[[i, 0]] = (n - 2 * i) as f64;
            transitions[[i, 0]] = if (2 * i) % 4 == 0 { 1.0 } else { 0.0 };
        }
        let p0 = [1.0, 0.0];
        let d = make_two_state_kernel(&time2, &state, &sort2, &utime, &p0, &i0, &hindx, &trmat);
        let gram = estimates(&d, &risk, &transitions).unwrap();
        let qr = estimates_general(&d, &risk, &transitions, 0, 1.0, true, Some(1)).unwrap();
        for (&a, &b) in gram.pstate.iter().zip(qr.pstate.iter()) {
            assert!((a - b).abs() <= 1e-13);
        }
        for (&a, &b) in gram.cumhaz.iter().zip(qr.cumhaz.iter()) {
            assert!((a - b).abs() <= 1e-13);
        }
        for (&a, &b) in gram.std_err.iter().zip(qr.std_err.iter()) {
            assert!((a - b).abs() <= 1e-11 * b.abs().max(1.0));
        }
        for (&a, &b) in gram.std_chaz.iter().zip(qr.std_chaz.iter()) {
            assert!((a - b).abs() <= 1e-11 * b.abs().max(1.0));
        }
        for (&a, &b) in gram.std_auc.iter().zip(qr.std_auc.iter()) {
            assert!((a - b).abs() <= 1e-11 * b.abs().max(1.0));
        }

        // Tiny p0 and tiny time steps fall back to QR instead of underflowing.
        let small_t = [1.0, 2.0, 3.0, 4.0];
        let tiny_t = [1e-150, 2e-150, 3e-150, 4e-150];
        let small_st = [2usize, 0, 2, 0];
        let small_s2 = [0usize, 1, 2, 3];
        let mut s_risk = Array2::<f64>::zeros((4, 2));
        let mut s_trans = Array2::<f64>::zeros((4, 1));
        for i in 0..4 {
            s_risk[[i, 0]] = (4 - i) as f64;
            s_trans[[i, 0]] = if small_st[i] == 2 { 1.0 } else { 0.0 };
        }
        for (times, p0, expect_none) in [
            (&small_t[..], [1e-200, 1.0], true),
            (&small_t[..], [1e-152, 1.0], false),
            (&tiny_t[..], [1.0, 0.0], false),
        ] {
            let d =
                make_two_state_kernel(times, &small_st, &small_s2, times, &p0, &i0, &hindx, &trmat);
            let got = estimates(&d, &s_risk, &s_trans);
            let qr = estimates_general(&d, &s_risk, &s_trans, 0, 1.0, true, Some(1));
            assert_eq!(got.is_none(), expect_none);
            assert_eq!(got.is_some(), qr.is_some());
            if let (Some(g), Some(q)) = (got, qr) {
                assert!(g.std_err[[0, 0]] > 0.0);
                assert_eq!(g.std_err, q.std_err);
                assert_eq!(g.std_auc, q.std_auc);
            }
        }
    }
}
