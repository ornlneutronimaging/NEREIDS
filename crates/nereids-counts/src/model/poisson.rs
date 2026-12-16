use super::*;

impl PoissonModel for CountsModel<'_> {
    fn has_background(&self) -> bool {
        self.data.background.iter().any(Option::is_some)
    }
    fn bins(&self, _: &[Option<u64>]) -> usize {
        self.data.informative_bins(self.config)
    }
    fn singular_information(&self, columns: &[usize]) -> PoissonError {
        let names = crate::fit::counts_parameter_names(self.config, self.data);
        crate::fit::singular_parameters(&names, columns)
    }
    fn expected(&self, p: &[f64]) -> Result<Vec<f64>, PoissonError> {
        let (mut o, s) = self.predict(p).map_err(PoissonError::Model)?;
        o.extend(s);
        Ok(o)
    }
    fn jacobian(&self, p: &[f64]) -> Result<Vec<Vec<f64>>, PoissonError> {
        self.jacobian(p).map_err(PoissonError::Model)
    }
}
