use pyo3::prelude::*;
use rayon::prelude::*;

type DendrogramHistory = Vec<(usize, usize, f64, usize)>;

#[derive(Debug, Clone, Copy, PartialEq)]
#[pyclass(module = "survival._survival", from_py_object)]
pub enum GroupingMethod {
    Hierarchical,
    KMeans,
    Domain,
    Automatic,
}

#[cfg(feature = "python")]
#[pymethods]
impl GroupingMethod {
    #[new]
    fn new(name: &str) -> PyResult<Self> {
        match name.to_lowercase().as_str() {
            "hierarchical" => Ok(GroupingMethod::Hierarchical),
            "kmeans" | "k-means" => Ok(GroupingMethod::KMeans),
            "domain" => Ok(GroupingMethod::Domain),
            "automatic" | "auto" => Ok(GroupingMethod::Automatic),
            _ => Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
                "Unknown grouping method",
            )),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
#[pyclass(module = "survival._survival", from_py_object)]
pub enum LinkageType {
    Single,
    Complete,
    Average,
    Ward,
}

#[cfg(feature = "python")]
#[pymethods]
impl LinkageType {
    #[new]
    fn new(name: &str) -> PyResult<Self> {
        match name.to_lowercase().as_str() {
            "single" => Ok(LinkageType::Single),
            "complete" => Ok(LinkageType::Complete),
            "average" => Ok(LinkageType::Average),
            "ward" => Ok(LinkageType::Ward),
            _ => Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
                "Unknown linkage type",
            )),
        }
    }
}

#[derive(Debug, Clone)]
#[pyclass(module = "survival._survival", from_py_object)]
pub struct VariableGroupingConfig {
    #[pyo3(get, set)]
    pub method: GroupingMethod,
    #[pyo3(get, set)]
    pub n_groups: Option<usize>,
    #[pyo3(get, set)]
    pub correlation_threshold: f64,
    #[pyo3(get, set)]
    pub linkage: LinkageType,
    #[pyo3(get, set)]
    pub max_iter: usize,
    #[pyo3(get, set)]
    pub seed: Option<u64>,
}

#[pymethods]
impl VariableGroupingConfig {
    #[new]
    #[pyo3(signature = (
        method=GroupingMethod::Automatic,
        n_groups=None,
        correlation_threshold=0.7,
        linkage=LinkageType::Average,
        max_iter=100,
        seed=None
    ))]
    pub fn new(
        method: GroupingMethod,
        n_groups: Option<usize>,
        correlation_threshold: f64,
        linkage: LinkageType,
        max_iter: usize,
        seed: Option<u64>,
    ) -> PyResult<Self> {
        if !(0.0..=1.0).contains(&correlation_threshold) {
            return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
                "correlation_threshold must be between 0 and 1",
            ));
        }

        Ok(VariableGroupingConfig {
            method,
            n_groups,
            correlation_threshold,
            linkage,
            max_iter,
            seed,
        })
    }
}

#[derive(Debug, Clone)]
#[pyclass(module = "survival._survival", from_py_object)]
pub struct FeatureGroup {
    #[pyo3(get)]
    pub group_id: usize,
    #[pyo3(get)]
    pub feature_indices: Vec<usize>,
    #[pyo3(get)]
    pub representative_feature: usize,
    #[pyo3(get)]
    pub group_importance: f64,
    #[pyo3(get)]
    pub internal_correlation: f64,
}

#[pymethods]
impl FeatureGroup {
    fn __repr__(&self) -> String {
        format!(
            "FeatureGroup(id={}, n_features={}, importance={:.4})",
            self.group_id,
            self.feature_indices.len(),
            self.group_importance
        )
    }
}

#[derive(Debug, Clone)]
#[pyclass(module = "survival._survival", from_py_object)]
pub struct VariableGroupingResult {
    #[pyo3(get)]
    pub groups: Vec<FeatureGroup>,
    #[pyo3(get)]
    pub feature_to_group: Vec<usize>,
    #[pyo3(get)]
    pub correlation_matrix: Vec<Vec<f64>>,
    #[pyo3(get)]
    pub dendrogram: Option<Vec<(usize, usize, f64, usize)>>,
    #[pyo3(get)]
    pub n_groups: usize,
    #[pyo3(get)]
    pub n_features: usize,
}

#[pymethods]
impl VariableGroupingResult {
    fn __repr__(&self) -> String {
        format!(
            "VariableGroupingResult(n_groups={}, n_features={})",
            self.n_groups, self.n_features
        )
    }

    #[cfg(feature = "python")]
    fn get_group(&self, group_id: usize) -> Option<FeatureGroup> {
        self.groups.iter().find(|g| g.group_id == group_id).cloned()
    }

    #[cfg(feature = "python")]
    fn get_feature_group(&self, feature_idx: usize) -> Option<usize> {
        self.feature_to_group.get(feature_idx).copied()
    }

    #[cfg(feature = "python")]
    fn get_group_by_feature(&self, feature_idx: usize) -> Option<FeatureGroup> {
        let group_id = self.feature_to_group.get(feature_idx)?;
        self.get_group(*group_id)
    }
}

fn compute_aggregated_features(
    shap_values: &[Vec<Vec<f64>>],
    n_samples: usize,
    n_features: usize,
    n_times: usize,
) -> (Vec<Vec<f64>>, Vec<f64>) {
    let inv_n_times = 1.0 / n_times as f64;
    let agg_one = |f: usize| {
        let mut vals = Vec::with_capacity(n_samples);
        let mut total_abs = 0.0;
        for sample in shap_values.iter().take(n_samples) {
            let s_abs: f64 = sample[f].iter().map(|v| v.abs()).sum();
            total_abs += s_abs;
            vals.push(s_abs * inv_n_times);
        }
        (vals, total_abs)
    };
    let per_feature: Vec<(Vec<f64>, f64)> = if n_features > 1
        && n_features.saturating_mul(n_samples).saturating_mul(n_times) >= 16_384
    {
        (0..n_features).into_par_iter().map(agg_one).collect()
    } else {
        (0..n_features).map(agg_one).collect()
    };

    let mut aggregated = Vec::with_capacity(n_features);
    let mut totals = Vec::with_capacity(n_features);
    for (v, t) in per_feature {
        aggregated.push(v);
        totals.push(t);
    }
    (aggregated, totals)
}

fn compute_correlation_from_aggregated(
    aggregated: &[Vec<f64>],
    n_samples: usize,
    n_features: usize,
) -> Vec<Vec<f64>> {
    if n_features == 0 {
        return Vec::new();
    }
    let inv_n = 1.0 / n_samples as f64;
    let center_one = |feat: &Vec<f64>| {
        let mean = feat.iter().sum::<f64>() * inv_n;
        let mut centered = Vec::with_capacity(n_samples);
        let mut var = 0.0;
        for &x in feat.iter().take(n_samples) {
            let d = x - mean;
            centered.push(d);
            var += d * d;
        }
        let std = (var * inv_n).sqrt().max(1e-12);
        (centered, std)
    };
    let centered_norm: Vec<(Vec<f64>, f64)> =
        if n_features > 1 && n_features.saturating_mul(n_samples) >= 16_384 {
            aggregated.par_iter().map(center_one).collect()
        } else {
            aggregated.iter().map(center_one).collect()
        };

    let build_row = |i: usize| {
        let (ref ci, std_i) = centered_norm[i];
        let mut row = vec![0.0; n_features];
        row[i] = 1.0;
        for j in (i + 1)..n_features {
            let (ref cj, std_j) = centered_norm[j];
            let cov: f64 = ci.iter().zip(cj.iter()).map(|(&a, &b)| a * b).sum::<f64>() * inv_n;
            row[j] = (cov / (std_i * std_j)).clamp(-1.0, 1.0);
        }
        row
    };
    let rows: Vec<Vec<f64>> = if n_features > 1
        && n_features
            .saturating_mul(n_features)
            .saturating_mul(n_samples)
            >= 65_536
    {
        (0..n_features).into_par_iter().map(build_row).collect()
    } else {
        (0..n_features).map(build_row).collect()
    };

    let mut corr = rows;
    for i in 0..n_features {
        let (head, tail) = corr.split_at_mut(i + 1);
        let row_i = &head[i];
        for (offset, row_j) in tail.iter_mut().enumerate() {
            row_j[i] = row_i[i + 1 + offset];
        }
    }
    corr
}

#[cfg(test)]
fn compute_shap_correlation_matrix(
    shap_values: &[Vec<Vec<f64>>],
    n_samples: usize,
    n_features: usize,
    n_times: usize,
) -> Vec<Vec<f64>> {
    let (aggregated, _) = compute_aggregated_features(shap_values, n_samples, n_features, n_times);
    compute_correlation_from_aggregated(&aggregated, n_samples, n_features)
}

#[inline]
fn cluster_pair_dist(
    mat: &[f64],
    sizes: &[usize],
    p: usize,
    id_a: usize,
    id_b: usize,
    linkage: LinkageType,
) -> f64 {
    let val = mat[id_a * p + id_b];
    match linkage {
        LinkageType::Single | LinkageType::Complete => val,
        LinkageType::Average => val / (sizes[id_a] * sizes[id_b]) as f64,
        LinkageType::Ward => val / (sizes[id_a] + sizes[id_b]) as f64,
    }
}

fn hierarchical_clustering(
    dist_matrix: &[Vec<f64>],
    n_features: usize,
    linkage: LinkageType,
    n_groups: Option<usize>,
    threshold: f64,
) -> (Vec<usize>, DendrogramHistory) {
    if n_features == 0 {
        return (Vec::new(), Vec::new());
    }

    let p = n_features;
    let mut mat = vec![0.0; p * p];
    for i in 0..p {
        for j in 0..p {
            mat[i * p + j] = dist_matrix[i][j];
        }
    }

    let mut clusters: Vec<Vec<usize>> = (0..p).map(|i| vec![i]).collect();
    let mut sizes: Vec<usize> = vec![1; p];
    let mut active_ids: Vec<usize> = (0..p).collect();
    let mut pos_of_id: Vec<usize> = (0..p).collect();
    let mut row_best_id: Vec<usize> = vec![usize::MAX; p];
    let mut row_best_dist: Vec<f64> = vec![f64::INFINITY; p];

    let recompute_row = |pos_i: usize,
                         active_ids: &[usize],
                         mat: &[f64],
                         sizes: &[usize],
                         row_best_id: &mut [usize],
                         row_best_dist: &mut [f64]| {
        let id_i = active_ids[pos_i];
        let mut best_d = f64::INFINITY;
        let mut best_partner = usize::MAX;
        for &id_j in &active_ids[(pos_i + 1)..] {
            let d = cluster_pair_dist(mat, sizes, p, id_i, id_j, linkage);
            if d < best_d {
                best_d = d;
                best_partner = id_j;
            }
        }
        row_best_dist[id_i] = best_d;
        row_best_id[id_i] = best_partner;
    };

    for pos_i in 0..p {
        recompute_row(
            pos_i,
            &active_ids,
            &mat,
            &sizes,
            &mut row_best_id,
            &mut row_best_dist,
        );
    }

    let mut dendrogram = Vec::new();
    let target_n = n_groups.unwrap_or(1).max(1);

    while active_ids.len() > target_n {
        let mut min_dist = f64::INFINITY;
        let mut merge_i = 0usize;
        let mut merge_j = 0usize;

        for (pos_i, &id_i) in active_ids.iter().enumerate() {
            let d = row_best_dist[id_i];
            if d < min_dist {
                min_dist = d;
                merge_i = pos_i;
                merge_j = pos_of_id[row_best_id[id_i]];
            }
        }

        if n_groups.is_none() && min_dist > threshold {
            break;
        }
        if !min_dist.is_finite() {
            break;
        }

        let id_a = active_ids[merge_i];
        let id_b = active_ids[merge_j];

        let cluster_j = clusters.remove(merge_j);
        let merged_size = clusters[merge_i].len() + cluster_j.len();
        dendrogram.push((merge_i, merge_j, min_dist, merged_size));
        clusters[merge_i].extend(cluster_j);

        active_ids.remove(merge_j);
        pos_of_id[id_b] = usize::MAX;
        for (pos, &id) in active_ids.iter().enumerate().skip(merge_j) {
            pos_of_id[id] = pos;
        }

        sizes[id_a] += sizes[id_b];
        let row_a = id_a * p;
        let row_b = id_b * p;
        for &id_c in &active_ids {
            if id_c == id_a {
                continue;
            }
            let updated = match linkage {
                LinkageType::Single => mat[row_a + id_c].min(mat[row_b + id_c]),
                LinkageType::Complete => mat[row_a + id_c].max(mat[row_b + id_c]),
                LinkageType::Average | LinkageType::Ward => mat[row_a + id_c] + mat[row_b + id_c],
            };
            mat[row_a + id_c] = updated;
            mat[id_c * p + id_a] = updated;
        }

        recompute_row(
            merge_i,
            &active_ids,
            &mat,
            &sizes,
            &mut row_best_id,
            &mut row_best_dist,
        );

        let n_active = active_ids.len();
        for pos_c in 0..n_active {
            if pos_c == merge_i {
                continue;
            }
            let id_c = active_ids[pos_c];
            let old_partner = row_best_id[id_c];
            if old_partner == id_a || old_partner == id_b {
                recompute_row(
                    pos_c,
                    &active_ids,
                    &mat,
                    &sizes,
                    &mut row_best_id,
                    &mut row_best_dist,
                );
            } else if pos_c < merge_i {
                let d_new = cluster_pair_dist(&mat, &sizes, p, id_c, id_a, linkage);
                let old_d = row_best_dist[id_c];
                if d_new < old_d
                    || (d_new == old_d
                        && (old_partner == usize::MAX || merge_i < pos_of_id[old_partner]))
                {
                    row_best_dist[id_c] = d_new;
                    row_best_id[id_c] = id_a;
                }
            }
        }
    }

    let mut feature_to_group = vec![0; n_features];
    for (group_id, cluster) in clusters.iter().enumerate() {
        for &feature in cluster {
            feature_to_group[feature] = group_id;
        }
    }

    (feature_to_group, dendrogram)
}

fn kmeans_clustering(
    features: &[Vec<f64>],
    n_features: usize,
    n_groups: usize,
    max_iter: usize,
    seed: u64,
) -> Vec<usize> {
    if n_features <= n_groups {
        return (0..n_features).collect();
    }

    let dim = features[0].len();

    let mut rng = crate::internal::rng::Rng::with_seed(seed);
    let mut centroids: Vec<Vec<f64>> = (0..n_groups)
        .map(|_| {
            let idx = rng.usize(0..n_features);
            features[idx].clone()
        })
        .collect();

    let mut assignments = vec![0; n_features];
    let mut sums = vec![0.0; n_groups * dim];
    let mut counts = vec![0usize; n_groups];

    for _ in 0..max_iter {
        let mut changed = false;

        for (i, feature) in features.iter().enumerate() {
            let mut min_dist = f64::INFINITY;
            let mut best_cluster = 0;

            for (k, centroid) in centroids.iter().enumerate() {
                let dist: f64 = feature
                    .iter()
                    .zip(centroid.iter())
                    .map(|(&f, &c)| {
                        let d = f - c;
                        d * d
                    })
                    .sum();

                if dist < min_dist {
                    min_dist = dist;
                    best_cluster = k;
                }
            }

            if assignments[i] != best_cluster {
                assignments[i] = best_cluster;
                changed = true;
            }
        }

        sums.fill(0.0);
        counts.fill(0);
        for (feature, &k) in features.iter().zip(assignments.iter()) {
            counts[k] += 1;
            let dst = &mut sums[k * dim..(k + 1) * dim];
            for d in 0..dim {
                dst[d] += feature[d];
            }
        }

        for (k, centroid) in centroids.iter_mut().enumerate() {
            let cnt = counts[k];
            if cnt > 0 {
                let inv_cnt = 1.0 / cnt as f64;
                let src = &sums[k * dim..(k + 1) * dim];
                for d in 0..dim {
                    centroid[d] = src[d] * inv_cnt;
                }
            }
        }

        if !changed {
            break;
        }
    }

    assignments
}

fn compute_internal_correlation(corr_matrix: &[Vec<f64>], features: &[usize]) -> f64 {
    if features.len() < 2 {
        return 1.0;
    }

    let mut total = 0.0;
    let mut count = 0;

    for i in 0..features.len() {
        for j in (i + 1)..features.len() {
            total += corr_matrix[features[i]][features[j]].abs();
            count += 1;
        }
    }

    if count > 0 { total / count as f64 } else { 1.0 }
}

#[pyfunction]
#[pyo3(signature = (shap_values, n_samples, n_features, n_times, config))]
pub fn group_variables(
    shap_values: Vec<Vec<Vec<f64>>>,
    n_samples: usize,
    n_features: usize,
    n_times: usize,
    config: &VariableGroupingConfig,
) -> PyResult<VariableGroupingResult> {
    if shap_values.len() != n_samples {
        return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
            "shap_values first dimension must match n_samples",
        ));
    }

    let config = config.clone();

    crate::interpretability::detach_gil(move || {
        let (aggregated, feature_totals) =
            compute_aggregated_features(&shap_values, n_samples, n_features, n_times);

        let corr_matrix = compute_correlation_from_aggregated(&aggregated, n_samples, n_features);

        let dist_matrix: Vec<Vec<f64>> = corr_matrix
            .iter()
            .map(|row| row.iter().map(|&c| 1.0 - c.abs()).collect())
            .collect();

        let (feature_to_group, dendrogram) = match config.method {
            GroupingMethod::Hierarchical | GroupingMethod::Automatic => {
                let (ftg, dend) = hierarchical_clustering(
                    &dist_matrix,
                    n_features,
                    config.linkage,
                    config.n_groups,
                    1.0 - config.correlation_threshold,
                );
                (ftg, Some(dend))
            }
            GroupingMethod::KMeans => {
                let n_groups = config
                    .n_groups
                    .unwrap_or((n_features as f64).sqrt() as usize)
                    .max(1);
                let ftg = kmeans_clustering(
                    &aggregated,
                    n_features,
                    n_groups,
                    config.max_iter,
                    config.seed.unwrap_or(crate::constants::DEFAULT_RANDOM_SEED),
                );
                (ftg, None)
            }
            GroupingMethod::Domain => {
                let ftg = (0..n_features).collect();
                (ftg, None)
            }
        };

        let n_groups = if feature_to_group.is_empty() {
            0
        } else {
            *feature_to_group.iter().max().unwrap_or(&0) + 1
        };

        let mut group_members: Vec<Vec<usize>> = vec![Vec::new(); n_groups];
        for (i, &g) in feature_to_group.iter().enumerate() {
            group_members[g].push(i);
        }

        let inv_nt = 1.0 / (n_samples * n_times) as f64;
        let groups: Vec<FeatureGroup> = group_members
            .into_iter()
            .enumerate()
            .map(|(g, indices)| {
                let representative = indices
                    .iter()
                    .copied()
                    .max_by(|&a, &b| feature_totals[a].total_cmp(&feature_totals[b]))
                    .unwrap_or(0);
                let importance = indices.iter().map(|&f| feature_totals[f]).sum::<f64>() * inv_nt;
                let internal_corr = compute_internal_correlation(&corr_matrix, &indices);

                FeatureGroup {
                    group_id: g,
                    feature_indices: indices,
                    representative_feature: representative,
                    group_importance: importance,
                    internal_correlation: internal_corr,
                }
            })
            .collect();

        Ok(VariableGroupingResult {
            groups,
            feature_to_group,
            correlation_matrix: corr_matrix,
            dendrogram,
            n_groups,
            n_features,
        })
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_correlation_matrix() {
        let shap = vec![
            vec![vec![1.0, 2.0], vec![2.0, 4.0]],
            vec![vec![1.5, 2.5], vec![3.0, 5.0]],
        ];

        let corr = compute_shap_correlation_matrix(&shap, 2, 2, 2);

        assert_eq!(corr.len(), 2);
        assert!((corr[0][0] - 1.0).abs() < 1e-10);
        assert!((corr[1][1] - 1.0).abs() < 1e-10);
    }

    #[test]
    fn test_hierarchical_clustering() {
        let dist = vec![
            vec![0.0, 0.1, 0.5, 0.6],
            vec![0.1, 0.0, 0.4, 0.5],
            vec![0.5, 0.4, 0.0, 0.1],
            vec![0.6, 0.5, 0.1, 0.0],
        ];

        let (assignments, _) =
            hierarchical_clustering(&dist, 4, LinkageType::Average, Some(2), 0.5);

        assert_eq!(assignments.len(), 4);
        assert_eq!(assignments[0], assignments[1]);
        assert_eq!(assignments[2], assignments[3]);
        assert_ne!(assignments[0], assignments[2]);
    }

    #[test]
    fn test_kmeans() {
        let features = vec![
            vec![1.0, 1.0],
            vec![1.1, 0.9],
            vec![5.0, 5.0],
            vec![4.9, 5.1],
        ];

        let assignments = kmeans_clustering(&features, 4, 2, 50, 42);

        assert_eq!(assignments.len(), 4);
        assert_eq!(assignments[0], assignments[1]);
        assert_eq!(assignments[2], assignments[3]);
    }

    #[test]
    fn test_group_variables() {
        let shap = vec![
            vec![vec![1.0, 2.0, 3.0]; 4],
            vec![vec![1.5, 2.5, 3.5]; 4],
            vec![vec![0.5, 1.5, 2.5]; 4],
        ];

        let config = VariableGroupingConfig::new(
            GroupingMethod::Automatic,
            None,
            0.7,
            LinkageType::Average,
            100,
            Some(42),
        )
        .unwrap();

        let result = group_variables(shap, 3, 4, 3, &config).unwrap();

        assert!(result.n_groups >= 1);
        assert_eq!(result.n_features, 4);
        assert_eq!(result.feature_to_group.len(), 4);
    }
}
