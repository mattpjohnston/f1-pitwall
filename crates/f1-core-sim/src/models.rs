use serde::{Deserialize, Serialize};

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

#[derive(Debug, Clone, Default, Deserialize, Serialize)]
pub struct SimSerializedModels {
    #[serde(default)]
    pub pm2: Option<BinaryPlattHgbdt>,
    #[serde(default)]
    pub cm1: Option<MulticlassTempHgbdt>,
    #[serde(default)]
    pub om1: Option<BinaryPlattHgbdt>,
    #[serde(default)]
    pub db0: Option<ScalerLinearModel>,
    #[serde(default)]
    pub scb1: Option<ScLogisticModel>,
}

#[inline]
fn eval_tree(nodes: &[TreeNode], features: &[f64]) -> f64 {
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

impl BinaryPlattHgbdt {
    pub fn predict_proba(&self, features: &[f64]) -> f64 {
        let mut raw = self.gbdt.baseline.first().copied().unwrap_or(0.0);
        for iter_trees in &self.gbdt.iterations {
            if let Some(tree) = iter_trees.first() {
                raw += eval_tree(tree, features);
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
        for iter_trees in &self.gbdt.iterations {
            for k in 0..iter_trees.len().min(3) {
                raw[k] += eval_tree(&iter_trees[k], features);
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
