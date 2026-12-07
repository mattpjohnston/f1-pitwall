use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct ObliviousSplit {
    pub feature_idx: usize,
    pub threshold: f64,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct ObliviousTree {
    pub splits: Vec<ObliviousSplit>,
    pub leaves: Vec<f64>,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct SerializedObliviousForest {
    pub scale: f64,
    pub bias: Vec<f64>,
    pub classes: Vec<i32>,
    pub trees: Vec<ObliviousTree>,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct BinaryPlattOblivious {
    pub forest: SerializedObliviousForest,
    pub logit_scale: f64,
    pub logit_bias: f64,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct MulticlassTempOblivious {
    pub forest: SerializedObliviousForest,
    pub temperature: f64,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct TreeNode {
    pub value: f64,
    pub feature_idx: i32,
    pub threshold: f64,
    pub left: usize,
    pub right: usize,
    pub is_leaf: bool,
    pub missing_left: bool,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct SerializedHgbdt {
    pub baseline: Vec<f64>,
    pub classes: Vec<i32>,
    pub iterations: Vec<Vec<Vec<TreeNode>>>,
    #[serde(default)]
    pub strict_lt: bool,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct BinaryPlattHgbdt {
    pub gbdt: SerializedHgbdt,
    pub logit_scale: f64,
    pub logit_bias: f64,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct MulticlassTempHgbdt {
    pub gbdt: SerializedHgbdt,
    pub temperature: f64,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct ScalerLinearModel {
    pub mean: Vec<f64>,
    pub scale: Vec<f64>,
    pub coef: Vec<f64>,
    pub intercept: f64,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct ScLogisticModel {
    pub mean: Vec<f64>,
    pub scale: Vec<f64>,
    pub coef: Vec<f64>,
    pub intercept: f64,
    pub horizon: usize,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct ScHawkesModel {
    pub global_lap_rate: f64,
    pub mean: Vec<f64>,
    pub scale: Vec<f64>,
    pub coef: Vec<f64>,
    pub intercept: f64,
    #[serde(default = "default_tau")]
    pub restart_decay_tau: f64,
}

fn default_tau() -> f64 {
    2.5
}

fn default_one_f64() -> f64 {
    1.0
}
fn default_sc_compress() -> f64 {
    0.55
}
fn default_quali_elas() -> f64 {
    0.68
}
fn default_p_sc_dnf() -> f64 {
    0.35
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct SimCalibrationParams {
    #[serde(default = "default_one_f64")]
    pub alpha_std_scale: f64,
    #[serde(default = "default_one_f64")]
    pub beta_std_scale: f64,
    #[serde(default = "default_one_f64")]
    pub lap_noise_scale: f64,
    #[serde(default = "default_one_f64")]
    pub pit_prob_scale: f64,
    #[serde(default)]
    pub overtake_logit_shift: f64,
    #[serde(default = "default_sc_compress")]
    pub sc_compress_factor: f64,
    #[serde(default = "default_one_f64")]
    pub dnf_rate_scale: f64,
    #[serde(default = "default_quali_elas")]
    pub prerace_quali_elasticity: f64,
    #[serde(default)]
    pub prerace_hist_blend: f64,
}

impl Default for SimCalibrationParams {
    fn default() -> Self {
        Self {
            alpha_std_scale: 1.0,
            beta_std_scale: 1.0,
            lap_noise_scale: 1.0,
            pit_prob_scale: 1.0,
            overtake_logit_shift: 0.0,
            sc_compress_factor: 0.55,
            dnf_rate_scale: 1.0,
            prerace_quali_elasticity: 0.68,
            prerace_hist_blend: 0.0,
        }
    }
}

#[derive(Debug, Clone, Default, Deserialize, Serialize)]
pub struct SimSerializedModels {
    #[serde(default)]
    pub pm2: Option<BinaryPlattHgbdt>,
    #[serde(default)]
    pub cm1: Option<MulticlassTempHgbdt>,
    #[serde(default)]
    pub om1: Option<BinaryPlattHgbdt>,
    #[serde(default)]
    pub pm2_cb: Option<BinaryPlattOblivious>,
    #[serde(default)]
    pub cm1_cb: Option<MulticlassTempOblivious>,
    #[serde(default)]
    pub om1_cb: Option<BinaryPlattOblivious>,
    #[serde(default)]
    pub cliff_cb: Option<BinaryPlattOblivious>,
    #[serde(default)]
    pub pm2_xgb: Option<BinaryPlattHgbdt>,
    #[serde(default)]
    pub cm1_xgb: Option<MulticlassTempHgbdt>,
    #[serde(default = "default_one_f64")]
    pub pm2_cb_weight: f64,
    #[serde(default = "default_one_f64")]
    pub cm1_cb_weight: f64,
    #[serde(default = "default_one_f64")]
    pub om1_cb_weight: f64,
    #[serde(default)]
    pub pm2_xgb_weight: f64,
    #[serde(default)]
    pub cm1_xgb_weight: f64,
    #[serde(default)]
    pub db0: Option<ScalerLinearModel>,
    #[serde(default)]
    pub scb1: Option<ScLogisticModel>,
    #[serde(default)]
    pub sc_hawkes: Option<ScHawkesModel>,
    #[serde(default = "default_p_sc_dnf")]
    pub p_sc_given_dnf: f64,
    #[serde(default)]
    pub sim_cal: SimCalibrationParams,
}

impl SimSerializedModels {
    #[inline]
    pub fn has_pit_model(&self) -> bool {
        self.pm2_cb.is_some() || self.pm2_xgb.is_some() || self.pm2.is_some()
    }

    #[inline]
    pub fn predict_pit_proba(&self, features: &[f64]) -> Option<f64> {
        let has_cb = self.pm2_cb.is_some();
        let has_xgb = self.pm2_xgb.is_some();
        let has_hg = self.pm2.is_some();
        if !has_cb && !has_xgb && !has_hg {
            return None;
        }
        let mut w_cb = if has_cb { self.pm2_cb_weight.clamp(0.0, 1.0) } else { 0.0 };
        let mut w_xgb = if has_xgb { self.pm2_xgb_weight.clamp(0.0, 1.0) } else { 0.0 };
        let w_hg = if has_hg { (1.0 - w_cb - w_xgb).max(0.0) } else { 0.0 };
        let mut w_sum = w_cb + w_xgb + w_hg;
        if w_sum <= 1e-9 {
            if has_xgb && !has_hg && !has_cb {
                w_xgb = 1.0;
                w_sum = 1.0;
            } else if has_cb && !has_hg {
                w_cb = 1.0;
                w_sum = 1.0;
            } else {
                return None;
            }
        }
        let mut acc = 0.0_f64;
        if w_cb > 1e-6 {
            if let Some(cb) = self.pm2_cb.as_ref() {
                acc += w_cb * cb.predict_proba(features);
            }
        }
        if w_xgb > 1e-6 {
            if let Some(xgb) = self.pm2_xgb.as_ref() {
                acc += w_xgb * xgb.predict_proba(features);
            }
        }
        if w_hg > 1e-6 {
            if let Some(hg) = self.pm2.as_ref() {
                acc += w_hg * hg.predict_proba(features);
            }
        }
        Some((acc / w_sum).clamp(0.0, 1.0))
    }

    #[inline]
    pub fn predict_compound_probs(&self, features: &[f64]) -> Option<[f64; 3]> {
        let has_cb = self.cm1_cb.is_some();
        let has_xgb = self.cm1_xgb.is_some();
        let has_hg = self.cm1.is_some();
        if !has_cb && !has_xgb && !has_hg {
            return None;
        }
        let mut w_cb = if has_cb { self.cm1_cb_weight.clamp(0.0, 1.0) } else { 0.0 };
        let mut w_xgb = if has_xgb { self.cm1_xgb_weight.clamp(0.0, 1.0) } else { 0.0 };
        let w_hg = if has_hg { (1.0 - w_cb - w_xgb).max(0.0) } else { 0.0 };
        let mut w_sum = w_cb + w_xgb + w_hg;
        if w_sum <= 1e-9 {
            if has_xgb && !has_hg && !has_cb {
                w_xgb = 1.0;
                w_sum = 1.0;
            } else if has_cb && !has_hg {
                w_cb = 1.0;
                w_sum = 1.0;
            } else {
                return None;
            }
        }
        let mut acc = [0.0_f64; 3];
        if w_cb > 1e-6 {
            if let Some(cb) = self.cm1_cb.as_ref() {
                let p = cb.predict_compound_probs(features);
                for k in 0..3 {
                    acc[k] += w_cb * p[k];
                }
            }
        }
        if w_xgb > 1e-6 {
            if let Some(xgb) = self.cm1_xgb.as_ref() {
                let p = xgb.predict_compound_probs(features);
                for k in 0..3 {
                    acc[k] += w_xgb * p[k];
                }
            }
        }
        if w_hg > 1e-6 {
            if let Some(hg) = self.cm1.as_ref() {
                let p = hg.predict_compound_probs(features);
                for k in 0..3 {
                    acc[k] += w_hg * p[k];
                }
            }
        }
        let inv = 1.0 / w_sum;
        Some([acc[0] * inv, acc[1] * inv, acc[2] * inv])
    }

    #[inline]
    pub fn predict_overtake_proba(&self, features: &[f64]) -> Option<f64> {
        match (self.om1_cb.as_ref(), self.om1.as_ref()) {
            (Some(cb), Some(hg)) => {
                let w = self.om1_cb_weight.clamp(0.0, 1.0);
                if w >= 0.999 {
                    Some(cb.predict_proba(features))
                } else if w <= 0.001 {
                    Some(hg.predict_proba(features))
                } else {
                    Some(w * cb.predict_proba(features) + (1.0 - w) * hg.predict_proba(features))
                }
            }
            (Some(cb), None) => Some(cb.predict_proba(features)),
            (None, Some(hg)) => Some(hg.predict_proba(features)),
            (None, None) => None,
        }
    }
}

#[inline]
fn eval_tree(nodes: &[TreeNode], features: &[f64], strict_lt: bool) -> f64 {
    if nodes.is_empty() {
        return 0.0;
    }
    let mut idx = 0_usize;
    loop {
        let node = &nodes[idx];
        if node.is_leaf {
            return node.value;
        }
        let fi = node.feature_idx.max(0) as usize;
        let x = features.get(fi).copied().unwrap_or(f64::NAN);
        let go_left = if x.is_nan() {
            node.missing_left
        } else if strict_lt {
            (x as f32) < (node.threshold as f32)
        } else {
            x <= node.threshold
        };
        idx = if go_left { node.left } else { node.right };
    }
}

#[inline]
fn sigmoid(z: f64) -> f64 {
    1.0 / (1.0 + (-z.clamp(-30.0, 30.0)).exp())
}

#[inline]
fn apply_platt(raw_prob: f64, scale: f64, bias: f64) -> f64 {
    let p_clip = raw_prob.clamp(1e-6, 1.0 - 1e-6);
    let logit = (p_clip / (1.0 - p_clip)).ln();
    sigmoid(scale * logit + bias).clamp(0.0, 1.0)
}

#[inline]
fn eval_oblivious_tree_idx(tree: &ObliviousTree, features: &[f64]) -> usize {
    let mut idx = 0_usize;
    for (d, sp) in tree.splits.iter().enumerate() {
        let x = features.get(sp.feature_idx).copied().unwrap_or(f64::NAN);
        if !x.is_nan() && x > sp.threshold {
            idx |= 1_usize << d;
        }
    }
    idx
}

impl BinaryPlattOblivious {
    pub fn predict_proba(&self, features: &[f64]) -> f64 {
        let mut raw = 0.0_f64;
        for tr in &self.forest.trees {
            let idx = eval_oblivious_tree_idx(tr, features);
            raw += tr.leaves.get(idx).copied().unwrap_or(0.0);
        }
        let bias0 = self.forest.bias.first().copied().unwrap_or(0.0);
        let z = raw * self.forest.scale + bias0;
        let p_raw = sigmoid(z);
        apply_platt(p_raw, self.logit_scale, self.logit_bias)
    }
}

impl MulticlassTempOblivious {
    pub fn predict_compound_probs(&self, features: &[f64]) -> [f64; 3] {
        let mut raw = [0.0_f64; 3];
        for tr in &self.forest.trees {
            let idx = eval_oblivious_tree_idx(tr, features);
            let base = idx * 3;
            for k in 0..3 {
                raw[k] += tr.leaves.get(base + k).copied().unwrap_or(0.0);
            }
        }
        for k in 0..3 {
            let b = self.forest.bias.get(k).copied().unwrap_or(0.0);
            raw[k] = raw[k] * self.forest.scale + b;
        }
        let max_raw = raw[0].max(raw[1]).max(raw[2]);
        let mut exp_raw = [0.0_f64; 3];
        let mut sum_exp = 0.0_f64;
        for k in 0..3 {
            let e = (raw[k] - max_raw).exp();
            exp_raw[k] = e;
            sum_exp += e;
        }
        let mut aligned = [0.0_f64; 3];
        for (idx, &cls) in self.forest.classes.iter().enumerate() {
            if idx < 3 && (0..=2).contains(&cls) {
                aligned[cls as usize] = exp_raw[idx] / sum_exp.max(1e-12);
            }
        }
        let temp = self.temperature.max(1e-3);
        let mut scaled = [0.0_f64; 3];
        for k in 0..3 {
            scaled[k] = aligned[k].clamp(1e-9, 1.0).ln() / temp;
        }
        let max_s = scaled[0].max(scaled[1]).max(scaled[2]);
        let mut out = [0.0_f64; 3];
        let mut out_sum = 0.0_f64;
        for k in 0..3 {
            let e = (scaled[k] - max_s).exp();
            out[k] = e;
            out_sum += e;
        }
        let inv = 1.0 / out_sum.max(1e-12);
        for v in &mut out {
            *v *= inv;
        }
        out
    }
}

impl BinaryPlattHgbdt {
    pub fn predict_proba(&self, features: &[f64]) -> f64 {
        let mut raw = self.gbdt.baseline.first().copied().unwrap_or(0.0);
        let strict_lt = self.gbdt.strict_lt;
        for iter_trees in &self.gbdt.iterations {
            if let Some(tree) = iter_trees.first() {
                raw += eval_tree(tree, features, strict_lt);
            }
        }
        let p_raw = 1.0 / (1.0 + (-raw).exp());
        apply_platt(p_raw, self.logit_scale, self.logit_bias)
    }
}

impl MulticlassTempHgbdt {
    pub fn predict_compound_probs(&self, features: &[f64]) -> [f64; 3] {
        let mut raw = [0.0_f64; 3];
        for k in 0..3 {
            raw[k] = self.gbdt.baseline.get(k).copied().unwrap_or(0.0);
        }
        let strict_lt = self.gbdt.strict_lt;
        for iter_trees in &self.gbdt.iterations {
            for k in 0..iter_trees.len().min(3) {
                raw[k] += eval_tree(&iter_trees[k], features, strict_lt);
            }
        }
        let max_raw = raw[0].max(raw[1]).max(raw[2]);
        let mut exp_raw = [0.0_f64; 3];
        let mut sum_exp = 0.0_f64;
        for k in 0..3 {
            let e = (raw[k] - max_raw).exp();
            exp_raw[k] = e;
            sum_exp += e;
        }
        let mut aligned = [0.0_f64; 3];
        for (idx, &cls) in self.gbdt.classes.iter().enumerate() {
            if idx < 3 && (0..=2).contains(&cls) {
                aligned[cls as usize] = exp_raw[idx] / sum_exp.max(1e-12);
            }
        }
        let temp = self.temperature.max(1e-3);
        let mut scaled = [0.0_f64; 3];
        for k in 0..3 {
            scaled[k] = aligned[k].clamp(1e-9, 1.0).ln() / temp;
        }
        let max_s = scaled[0].max(scaled[1]).max(scaled[2]);
        let mut out = [0.0_f64; 3];
        let mut out_sum = 0.0_f64;
        for k in 0..3 {
            let e = (scaled[k] - max_s).exp();
            out[k] = e;
            out_sum += e;
        }
        let inv = 1.0 / out_sum.max(1e-12);
        for v in &mut out {
            *v *= inv;
        }
        out
    }
}

impl ScalerLinearModel {
    pub fn predict(&self, features: &[f64]) -> f64 {
        let mut acc = self.intercept;
        for i in 0..self.coef.len().min(features.len()) {
            let s = self.scale.get(i).copied().unwrap_or(1.0).max(1e-12);
            let m = self.mean.get(i).copied().unwrap_or(0.0);
            acc += self.coef[i] * ((features[i] - m) / s);
        }
        acc
    }
}

impl ScLogisticModel {
    pub fn predict_per_lap_hazard(&self, circuit_sc_rate: f64, is_opening: f64, rainfall: f64) -> f64 {
        let x = [circuit_sc_rate, is_opening, rainfall];
        let mut z = self.intercept;
        for i in 0..3 {
            let s = self.scale.get(i).copied().unwrap_or(1.0).max(1e-12);
            let m = self.mean.get(i).copied().unwrap_or(0.0);
            let c = self.coef.get(i).copied().unwrap_or(0.0);
            z += c * ((x[i] - m) / s);
        }
        let prob_h = sigmoid(z).clamp(0.0, 1.0);
        let h = (self.horizon.max(1)) as f64;
        (1.0 - (1.0 - prob_h).powf(1.0 / h)).clamp(0.0, 1.0)
    }
}

impl ScHawkesModel {
    #[allow(clippy::too_many_arguments)]
    pub fn predict_per_lap_hazard(
        &self,
        lap: i32,
        total_laps: i32,
        circuit_sc_rate: f64,
        rainfall: i32,
        prev_sc_count: i32,
        laps_since_sc: Option<i32>,
        pack_tightness: f64,
    ) -> f64 {
        let lap_frac = ((lap as f64) / (total_laps.max(1) as f64)).clamp(0.0, 1.0);
        let excite = match laps_since_sc {
            Some(dt) if prev_sc_count > 0 && dt <= 8 => {
                (-(dt.max(1) as f64) / self.restart_decay_tau.max(0.5)).exp()
            }
            _ => 0.0,
        };
        let x = [
            if lap == 1 { 1.0 } else { 0.0 },
            if lap == 2 || lap == 3 { 1.0 } else { 0.0 },
            lap_frac,
            if lap_frac >= 0.65 { 1.0 } else { 0.0 },
            circuit_sc_rate.clamp(0.0, 0.25),
            if rainfall > 0 { 1.0 } else { 0.0 },
            (prev_sc_count.min(3)) as f64,
            excite,
            pack_tightness.clamp(0.0, 1.0),
        ];
        let mut z = self.intercept;
        for i in 0..self.coef.len().min(x.len()) {
            let s = self.scale.get(i).copied().unwrap_or(1.0).max(1e-12);
            let m = self.mean.get(i).copied().unwrap_or(0.0);
            z += self.coef[i] * ((x[i] - m) / s);
        }
        sigmoid(z.clamp(-20.0, 20.0)).clamp(0.001, 0.65)
    }
}

pub fn shift_binary_prob(p: f64, logit_shift: f64) -> f64 {
    if logit_shift.abs() < 1e-9 {
        return p.clamp(0.0, 1.0);
    }
    let pc = p.clamp(1e-6, 1.0 - 1e-6);
    let z = (pc / (1.0 - pc)).ln() + logit_shift;
    sigmoid(z).clamp(0.0, 1.0)
}
