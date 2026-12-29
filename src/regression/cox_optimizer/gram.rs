//! The right-censored Breslow and Efron evaluation with its information built
//! from two weighted Gram matrices ([`crate::regression::cox_gram`]).
//!
//! The log-likelihood and score are those of R's sweep, bit for bit. A sweep
//! that meets an extreme risk or a non-finite weight or information entry
//! returns `None`, and the caller evaluates R's sweep instead, so overflow and
//! missing values behave as they do there.

use super::*;
pub(super) use crate::regression::cox_gram::GRAM_MIN_VARIABLES;
use crate::regression::cox_gram::{CoxGram, IntervalWeights};
use ndarray::s;

/// Scratch storage of [`CoxData::coxfit6_gram`].
#[derive(Debug)]
pub(crate) struct GramWorkspace {
    risk_set: RiskSetSums,
    tied: RiskSetSums,
    /// Each subject's risk, then its weight `omega`.
    weight: Vec<f64>,
    /// Each time group's `(start, end, stratum, alpha, gamma)`, in sweep order.
    groups: Vec<(usize, usize, usize, f64, f64)>,
    /// Counting data: each row's entry time, read from the walk once.
    entry: Vec<f64>,
    /// Counting data: each death time's stratum and `(time, alpha, gamma)`,
    /// in walk order.
    death_times: Vec<(usize, (f64, f64, f64))>,
    intervals: IntervalWeights,
    gram: CoxGram,
    /// Reused per-chunk [`CoxGram`] accumulators for parallel single-stratum sweeps.
    chunk_grams: Vec<CoxGram>,
}

impl GramWorkspace {
    pub(super) fn new(n: usize, nvar: usize) -> Self {
        Self {
            risk_set: RiskSetSums::zeros(nvar, false),
            tied: RiskSetSums::zeros(nvar, false),
            weight: vec![0.0; n],
            groups: Vec::new(),
            entry: Vec::new(),
            death_times: Vec::new(),
            intervals: IntervalWeights::default(),
            gram: CoxGram::new(n, nvar),
            chunk_grams: Vec::new(),
        }
    }
}

impl CoxData {
    /// Parallel tie-aligned single-stratum evaluation of [`Self::coxfit6_gram`].
    fn coxfit6_gram_parallel_single(
        &self,
        beta: &[f64],
        zero_eta: bool,
        eta: &mut [f64],
        workspace: &mut GramWorkspace,
        u: &mut [f64],
        imat: &mut Array2<f64>,
    ) -> Option<f64> {
        let n = self.time.len();
        let nvar = u.len();
        let time = self.time.as_slice().expect("contiguous");
        let status = self.status.as_slice().expect("contiguous");
        let weights = self.weights.as_slice().expect("contiguous");
        let offset = self.offset.as_slice().expect("contiguous");
        let covar = self.covar.as_slice().expect("row-major covariates");

        let chunks = tie_aligned_chunks(time, 0, n, 3072, 1024);
        if chunks.len() < 2 {
            return None;
        }
        let n_chunks = chunks.len();
        workspace.weight.resize(n, 0.0);

        // Pass 1: compute eta & risk in parallel chunks, plus first-moment totals for c > 0.
        let eta_slices = split_mut_by_ranges(eta, 0, &chunks);
        let risk_slices = split_mut_by_ranges(&mut workspace.weight, 0, &chunks);
        let totals: Vec<Option<(f64, Vec<f64>)>> = chunks
            .par_iter()
            .enumerate()
            .zip(eta_slices.into_par_iter())
            .zip(risk_slices.into_par_iter())
            .map(|(((c, &(c_start, c_end)), eta_c), risk_c)| {
                let x_c = &covar[c_start * nvar..c_end * nvar];
                let ok = compute_eta_and_risk_chunk(
                    x_c,
                    &offset[c_start..c_end],
                    &weights[c_start..c_end],
                    beta,
                    zero_eta,
                    self.unit_weights,
                    self.all_zero_offset,
                    nvar,
                    eta_c,
                    risk_c,
                );
                if !ok {
                    return None;
                }
                if c == 0 {
                    return Some((0.0, Vec::new()));
                }
                let mut denom = 0.0;
                let mut a = vec![0.0; nvar];
                for (&r, xr) in risk_c.iter().zip(x_c.chunks_exact(nvar)) {
                    denom += r;
                    for (aj, &xj) in a.iter_mut().zip(xr) {
                        *aj += r * xj;
                    }
                }
                Some((denom, a))
            })
            .collect();

        let mut chunk_totals = Vec::with_capacity(n_chunks);
        for item in totals {
            chunk_totals.push(item?);
        }

        // Pass 2: suffix-sum chunk totals into starting risk-set bases.
        let mut bases: Vec<(f64, Vec<f64>)> = vec![(0.0, vec![0.0; nvar]); n_chunks];
        for c in (0..n_chunks - 1).rev() {
            let (left, right) = bases.split_at_mut(c + 1);
            let (next_d, ref next_a) = right[0];
            let (tot_d, ref tot_a) = chunk_totals[c + 1];
            left[c].0 = next_d + tot_d;
            for j in 0..nvar {
                left[c].1[j] = next_a[j] + tot_a[j];
            }
        }

        // Pass 3: parallel descending sweep per chunk for loglik, score, mean Gram & alphas.
        let risk_ref: &[f64] = &workspace.weight;
        let eta_ref: &[f64] = eta;
        if workspace.chunk_grams.len() < n_chunks {
            let mean_block = 256.min(n.div_ceil(n_chunks).max(1));
            workspace
                .chunk_grams
                .resize_with(n_chunks, || CoxGram::new(mean_block, nvar));
        }
        let chunk_grams = &mut workspace.chunk_grams[..n_chunks];
        type ChunkSweep = (f64, Vec<f64>, Vec<(usize, usize, f64, f64)>, f64);
        let sweep_parts: Vec<Option<ChunkSweep>> = chunks
            .par_iter()
            .zip(bases.into_par_iter())
            .zip(chunk_grams.par_iter_mut())
            .map(|((&(c_start, c_end), (base_d, base_a)), local_gram)| {
                local_gram.clear();
                let mut risk_set = RiskSetSums {
                    count: 0,
                    weight: 0.0,
                    denom: base_d,
                    a: base_a,
                    cmat: Vec::new(),
                };
                let mut tied = RiskSetSums::zeros(nvar, false);
                let mut local_u = vec![0.0; nvar];
                let mut local_ll = 0.0;
                let mut alpha_sum = 0.0;
                let mut local_groups = Vec::new();
                let mut end = c_end;
                while end > c_start {
                    let t = time[end - 1];
                    let mut start = end - 1;
                    while start > c_start && time[start - 1] == t {
                        start -= 1;
                    }
                    let ndead = if end - start == 1 {
                        usize::from(status[start] != 0)
                    } else {
                        status[start..end].iter().filter(|&&s| s != 0).count()
                    };
                    let tied_sums = self.efron && ndead > 1;
                    if tied_sums {
                        tied.clear();
                    }
                    let mut death_weight = 0.0;
                    for person in (start..end).rev() {
                        let weight = if self.unit_weights {
                            1.0
                        } else {
                            weights[person]
                        };
                        let risk = risk_ref[person];
                        let x = &covar[person * nvar..(person + 1) * nvar];
                        risk_set.add(weight, risk, x);
                        if status[person] != 0 {
                            if tied_sums {
                                tied.add(weight, risk, x);
                            }
                            death_weight += weight;
                            if !zero_eta {
                                local_ll += weight * eta_ref[person];
                            }
                            add_scaled(&mut local_u, weight, x);
                        }
                    }
                    let (mut alpha, mut gamma) = (0.0, 0.0);
                    if ndead > 0 {
                        let set_ll;
                        (set_ll, alpha, gamma) = self.gram_death_time(
                            &risk_set,
                            &tied,
                            ndead,
                            death_weight,
                            &mut local_u,
                            local_gram,
                        )?;
                        local_ll += set_ll;
                        alpha_sum += alpha;
                    }
                    local_groups.push((start, end, alpha, gamma));
                    end = start;
                }
                Some((local_ll, local_u, local_groups, alpha_sum))
            })
            .collect();

        let mut parts = Vec::with_capacity(n_chunks);
        let mut alpha_bases = Vec::with_capacity(n_chunks);
        let mut running_alpha = 0.0;
        for item in sweep_parts {
            let part = item?;
            alpha_bases.push(running_alpha);
            running_alpha += part.3;
            parts.push(part);
        }

        // Pass 5: parallel forward omega weighting + chunk-local weighted Gram GEMM.
        let omega_slices = split_mut_by_ranges(&mut workspace.weight, 0, &chunks);
        let gram_ok: Vec<bool> = chunks
            .par_iter()
            .zip(parts.par_iter())
            .zip(alpha_bases.into_par_iter())
            .zip(omega_slices.into_par_iter())
            .zip(chunk_grams.par_iter_mut())
            .map(
                |((((&(c_start, c_end), (_, _, groups, _)), alpha_base), omega_c), local_gram)| {
                    let mut cumulative = alpha_base;
                    for &(start, end, alpha, gamma) in groups.iter().rev() {
                        let before = cumulative;
                        cumulative += alpha;
                        for person in start..end {
                            let share = if status[person] != 0 {
                                before + gamma
                            } else {
                                cumulative
                            };
                            let omega = omega_c[person - c_start] * share;
                            if !omega.is_finite() {
                                return false;
                            }
                            omega_c[person - c_start] = omega;
                        }
                    }
                    local_gram.finish(self.covar.slice(s![c_start..c_end, ..]), omega_c);
                    true
                },
            )
            .collect();
        if !gram_ok.into_iter().all(|ok| ok) {
            return None;
        }

        let mut loglik = 0.0;
        for (ll, lu, _, _) in parts.into_iter().rev() {
            loglik += ll;
            for (dst, src) in u.iter_mut().zip(lu) {
                *dst += src;
            }
        }
        // Finish returns &Array2 from each cached CoxGram without allocating copies.
        for local_gram in chunk_grams.iter_mut().rev() {
            let g = local_gram.finish(self.covar.slice(s![0..0, ..]), &[]);
            for k in 0..nvar {
                for i in k..nvar {
                    imat[(k, i)] += g[(k, i)];
                }
            }
        }
        let finite = loglik.is_finite()
            && u.iter().all(|value| value.is_finite())
            && (0..nvar).all(|k| (k..nvar).all(|i| imat[(k, i)].is_finite()));
        finite.then_some(loglik)
    }

    /// The evaluation of [`Self::coxfit6`] with Gram-matrix information, or
    /// `None` when it meets an extreme risk or a non-finite value; the caller
    /// then runs R's sweep on zeroed `u` and `imat`.
    pub(super) fn coxfit6_gram(
        &self,
        beta: &[f64],
        eta: &mut [f64],
        workspace: &mut GramWorkspace,
        u: &mut [f64],
        imat: &mut Array2<f64>,
    ) -> Option<f64> {
        let n = self.time.len();
        let nvar = u.len();
        let zero_eta = self.all_zero_offset && beta.iter().all(|&b| b == 0.0);
        let allow_parallel = (self.efron && n >= 8_192) || (!self.efron && n >= 48_000);
        if allow_parallel && self.stratum_bounds.len() == 1 {
            if let Some(ll) =
                self.coxfit6_gram_parallel_single(beta, zero_eta, eta, workspace, u, imat)
            {
                return Some(ll);
            }
            // Fall through on single tie-group or extreme risk: clear u/imat before retry.
            u.fill(0.0);
            imat.fill(0.0);
        }

        let row = self.rows();
        if zero_eta {
            eta.fill(0.0);
        } else {
            self.fill_linear_predictors(beta, eta);
        }
        let allow_fast_exp = (self.efron && n >= 256) || (!self.efron && n >= 48_000);
        if allow_fast_exp {
            let weights = self.weights.as_slice().expect("contiguous");
            workspace.weight.resize(n, 0.0);
            if !fill_risk_from_eta(
                eta,
                weights,
                zero_eta,
                self.unit_weights,
                false,
                &mut workspace.weight,
            ) {
                return None;
            }
        }
        workspace.groups.clear();
        workspace.gram.clear();
        workspace.risk_set.clear();
        let mut loglik = 0.0;
        let mut stratum = 0;
        let mut end = n;
        while end > 0 {
            if self.stratum_end[end - 1] == 1 {
                workspace.risk_set.clear();
                stratum += 1;
            }
            let time = self.time[end - 1];
            let mut start = end - 1;
            while start > 0 && self.stratum_end[start - 1] != 1 && self.time[start - 1] == time {
                start -= 1;
            }
            let ndead = (start..end)
                .filter(|&person| self.status[person] != 0)
                .count();
            let tied_sums = self.efron && ndead > 1;
            if tied_sums {
                workspace.tied.clear();
            }
            let mut death_weight = 0.0;
            for person in (start..end).rev() {
                let (weight, x) = (self.weights[person], row(person));
                let risk = if allow_fast_exp {
                    workspace.weight[person]
                } else {
                    let r = if zero_eta {
                        weight
                    } else {
                        eta[person].exp() * weight
                    };
                    if !(1e-100..=1e100).contains(&r) {
                        return None;
                    }
                    workspace.weight[person] = r;
                    r
                };
                workspace.risk_set.add(weight, risk, x);
                if self.status[person] != 0 {
                    if tied_sums {
                        workspace.tied.add(weight, risk, x);
                    }
                    death_weight += weight;
                    if !zero_eta {
                        loglik += weight * eta[person];
                    }
                    add_scaled(u, weight, x);
                }
            }
            let (mut alpha, mut gamma) = (0.0, 0.0);
            if ndead > 0 {
                let set_loglik;
                (set_loglik, alpha, gamma) = self.gram_death_time(
                    &workspace.risk_set,
                    &workspace.tied,
                    ndead,
                    death_weight,
                    u,
                    &mut workspace.gram,
                )?;
                loglik += set_loglik;
            }
            workspace.groups.push((start, end, stratum, alpha, gamma));
            end = start;
        }

        // Each subject's weight: the alphas of the death times it is at risk
        // at, with its own death time's gamma in place of that time's alpha.
        let mut cumulative = 0.0;
        let mut current = usize::MAX;
        for &(start, end, stratum, alpha, gamma) in workspace.groups.iter().rev() {
            if stratum != current {
                cumulative = 0.0;
                current = stratum;
            }
            let before = cumulative;
            cumulative += alpha;
            for person in start..end {
                let share = if self.status[person] != 0 {
                    before + gamma
                } else {
                    cumulative
                };
                let omega = workspace.weight[person] * share;
                if !omega.is_finite() {
                    return None;
                }
                workspace.weight[person] = omega;
            }
        }
        let gram = workspace.gram.finish(self.covar.view(), &workspace.weight);
        for k in 0..nvar {
            for i in k..nvar {
                imat[(k, i)] = gram[(k, i)];
            }
        }
        let finite = loglik.is_finite()
            && u.iter().all(|value| value.is_finite())
            && (0..nvar).all(|k| (k..nvar).all(|i| imat[(k, i)].is_finite()));
        finite.then_some(loglik)
    }

    /// R's Breslow or Efron steps at one death time of `ndead` deaths, whose
    /// case weights total `death_weight`: subtracts the steps' means from the
    /// score as `death_time_update` does, records their mean rows, and
    /// returns the set's log-likelihood term with its `alpha` and `gamma`.
    fn gram_death_time(
        &self,
        risk_set: &RiskSetSums,
        tied: &RiskSetSums,
        ndead: usize,
        death_weight: f64,
        u: &mut [f64],
        gram: &mut CoxGram,
    ) -> Option<(f64, f64, f64)> {
        let steps = if self.efron { ndead } else { 1 };
        let wtave = death_weight / steps as f64;
        if steps == 1 {
            let denom = risk_set.denom;
            let set_loglik = 0.0 - wtave * denom.ln();
            let mut mean_row = gram.mean_row();
            for (i, (score, mean)) in u.iter_mut().zip(mean_row.iter_mut()).enumerate() {
                *mean = risk_set.a[i] / denom;
                *score -= wtave * *mean;
            }
            gram.push_mean(wtave);
            let alpha = wtave / denom;
            return Some((set_loglik, alpha, alpha));
        }

        let mut step_sums = EfronStepSums::default();
        let (set_loglik, sum_r, sum_sr, alpha, gamma) =
            efron_step_totals(steps, wtave, risk_set.denom, tied.denom, &mut step_sums);
        subtract_efron_score(risk_set, tied, steps, wtave, sum_r, sum_sr, &step_sums, u);
        gram.push_tie_set(&step_sums, &risk_set.a, &tied.a, risk_set.denom, wtave)?;
        Some((set_loglik, alpha, gamma))
    }

    /// [`Self::agfit4`]'s walk on risks centred at zero, with Gram-matrix
    /// information; `None` sends the caller to the walk on zeroed `u` and
    /// `imat`. A row at risk over `(entry, stop]` is weighted by the alphas of
    /// the death times in that interval ([`IntervalWeights`]), a difference of
    /// double-double prefix sums, so short intervals late in follow-up keep
    /// their precision.
    pub(super) fn agfit4_gram(
        &self,
        walk: &AgWalk,
        eta: &[f64],
        risk: &[f64],
        workspace: &mut GramWorkspace,
        u: &mut [f64],
        imat: &mut Array2<f64>,
    ) -> Option<f64> {
        let nvar = u.len();
        let row = self.rows();
        if workspace.entry.is_empty() {
            workspace.entry = vec![0.0; self.time.len()];
            for &(entry, person) in &walk.by_entry {
                workspace.entry[person] = entry;
            }
        }
        workspace.gram.clear();
        workspace.death_times.clear();
        workspace.weight.fill(0.0);
        let mut loglik = 0.0;
        for (stratum, (&(start, end), &(b_start, b_end))) in
            walk.bounds.iter().zip(&walk.block_bounds).enumerate()
        {
            workspace.risk_set.clear();
            let (by_stop, by_entry) = (&walk.by_stop[start..end], &walk.by_entry[start..end]);
            let blocks = &walk.death_blocks[b_start..b_end];
            let (mut joined, mut left) = (0, 0);
            for &block in blocks {
                let time = by_stop[block.first_death].time;
                while left < block.entry_end {
                    let person = by_entry[left].1;
                    workspace
                        .risk_set
                        .remove(self.weights[person], risk[person], row(person));
                    left += 1;
                }
                while joined < block.stop_end {
                    let person = by_stop[joined].row;
                    workspace
                        .risk_set
                        .add(self.weights[person], risk[person], row(person));
                    joined += 1;
                }
                let ndead = block.ndead;
                let tied_sums = self.efron && ndead > 1;
                if tied_sums {
                    workspace.tied.clear();
                }
                let mut death_weight = 0.0;
                for joining in &by_stop[block.first_death..block.stop_end] {
                    if !joining.death {
                        continue;
                    }
                    let person = joining.row;
                    let (weight, x) = (self.weights[person], row(person));
                    if tied_sums {
                        workspace.tied.add(weight, risk[person], x);
                    }
                    death_weight += weight;
                    loglik += weight * (eta[person] - 0.0);
                    add_scaled(u, weight, x);
                }
                let (set_loglik, alpha, gamma) = self.gram_death_time(
                    &workspace.risk_set,
                    &workspace.tied,
                    ndead,
                    death_weight,
                    u,
                    &mut workspace.gram,
                )?;
                loglik += set_loglik;
                workspace.death_times.push((stratum, (time, alpha, gamma)));
            }
        }

        // Each row's weight: the alphas of the death times in (entry, stop],
        // with its own death time's gamma in place of that time's alpha.
        let mut taken = 0;
        for (stratum, &(start, end)) in walk.bounds.iter().enumerate() {
            let count = workspace.death_times[taken..]
                .iter()
                .take_while(|time| time.0 == stratum)
                .count();
            let times = &workspace.death_times[taken..taken + count];
            taken += count;
            workspace.intervals.reset(times.iter().map(|time| &time.1));
            for joining in &walk.by_stop[start..end] {
                let person = joining.row;
                let share =
                    workspace
                        .intervals
                        .share(workspace.entry[person], joining.time, joining.death);
                let omega = risk[person] * share;
                if !omega.is_finite() {
                    return None;
                }
                workspace.weight[person] = omega;
            }
        }
        let gram = workspace.gram.finish(self.covar.view(), &workspace.weight);
        for k in 0..nvar {
            for i in k..nvar {
                imat[(k, i)] = gram[(k, i)];
            }
        }
        let finite = loglik.is_finite()
            && u.iter().all(|value| value.is_finite())
            && (0..nvar).all(|k| (k..nvar).all(|i| imat[(k, i)].is_finite()));
        finite.then_some(loglik)
    }
}
