use crate::kkt_assembly::KktStep;
use crate::nlp_model::AcOpfModel;

/// Zero-allocation scratch workspace for the hot IPM iteration loop, SOC, and restoration (`#07`, `11A`).
#[derive(Debug, Clone, Default)]
pub struct IpmScratch {
    pub r_x: Vec<f64>,
    pub rhs_full: Vec<f64>,
    pub r_zl: Vec<f64>,
    pub r_zu: Vec<f64>,
    pub r_si: Vec<f64>,
    pub rhs_soc: Vec<f64>,
    pub zeros_x: Vec<f64>,
    pub zeros_i: Vec<f64>,
    pub aff: KktStep,
    pub cor: KktStep,
    pub mcc: KktStep,
    pub soc: KktStep,
    pub comb: KktStep,
    pub mask_cur: Vec<bool>,
}

impl IpmScratch {
    pub fn new(model: &AcOpfModel<'_>) -> Self {
        let (nx, me, mi) = (model.nx, model.me, model.mi);
        Self {
            r_x: vec![0.0; nx],
            rhs_full: vec![0.0; nx + me + mi],
            r_zl: vec![0.0; nx],
            r_zu: vec![0.0; nx],
            r_si: vec![0.0; mi],
            rhs_soc: vec![0.0; nx + me + mi],
            zeros_x: vec![0.0; nx],
            zeros_i: vec![0.0; mi],
            aff: KktStep::zeros(nx, me, mi),
            cor: KktStep::zeros(nx, me, mi),
            mcc: KktStep::zeros(nx, me, mi),
            soc: KktStep::zeros(nx, me, mi),
            comb: KktStep::zeros(nx, me, mi),
            mask_cur: Vec::with_capacity(nx * 2 + mi),
        }
    }

    pub fn ensure(&mut self, nx: usize, me: usize, mi: usize) {
        if self.r_x.len() != nx {
            self.r_x.resize(nx, 0.0);
            self.r_zl.resize(nx, 0.0);
            self.r_zu.resize(nx, 0.0);
            self.zeros_x.resize(nx, 0.0);
        }
        if self.r_si.len() != mi { self.r_si.resize(mi, 0.0); self.zeros_i.resize(mi, 0.0); }
        if self.rhs_full.len() != nx + me + mi {
            self.rhs_full.resize(nx + me + mi, 0.0);
            self.rhs_soc.resize(nx + me + mi, 0.0);
        }
        self.aff.ensure(nx, me, mi);
        self.cor.ensure(nx, me, mi);
        self.mcc.ensure(nx, me, mi);
        self.soc.ensure(nx, me, mi);
        self.comb.ensure(nx, me, mi);
    }
}
