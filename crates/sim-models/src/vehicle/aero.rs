//! Coefficienti aerodinamici tabellari con interpolazione bilineare.

use super::config::ConfigError;
use std::f64::consts::PI;

/// Tolleranza sugli estremi della griglia aoa, rad.
const AOA_TOL: f64 = 1e-9;

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AeroCoeffs {
    /// Coefficiente di forza assiale (positivo = resistenza lungo -x corpo).
    pub ca: f64,
    /// Coefficiente di forza normale, `>= 0`: modulo della forza normale, che
    /// e' sempre opposta alla componente trasversale della velocita' relativa.
    pub cn: f64,
    /// Posizione del centro di pressione, m dall'ugello.
    pub xcp: f64,
}

pub trait Aero {
    fn coeffs(&self, mach: f64, aoa_rad: f64) -> AeroCoeffs;
}

/// Tabelle indicizzate `[mach][aoa]`, aoa in rad da 0 a pi.
///
/// Convenzione (verificata da `new`): la griglia aoa copre esattamente
/// `[0, pi]` e `cn >= 0` ovunque. Il verso della forza normale lo decide chi
/// usa i coefficienti (opposto alla velocita' trasversale), non il segno di
/// `cn`: un `cn < 0` renderebbe destabilizzante la coppia aerodinamica.
#[derive(Debug, Clone, PartialEq)]
pub struct TableAero {
    mach: Vec<f64>,
    aoa: Vec<f64>,
    ca: Vec<Vec<f64>>,
    cn: Vec<Vec<f64>>,
    xcp: Vec<Vec<f64>>,
}

fn check_grid(name: &str, g: &[f64]) -> Result<(), ConfigError> {
    if g.len() < 2 || g.iter().any(|v| !v.is_finite()) || g.windows(2).any(|w| w[1] <= w[0]) {
        return Err(ConfigError::Invalid(format!(
            "griglia {name}: servono almeno 2 nodi finiti strettamente crescenti"
        )));
    }
    Ok(())
}

fn check_table(name: &str, t: &[Vec<f64>], rows: usize, cols: usize) -> Result<(), ConfigError> {
    if t.len() != rows
        || t.iter()
            .any(|r| r.len() != cols || r.iter().any(|v| !v.is_finite()))
    {
        return Err(ConfigError::Invalid(format!(
            "tabella {name}: attesa {rows}x{cols} di valori finiti"
        )));
    }
    Ok(())
}

/// Indice del segmento e frazione in [0, 1], con clamp ai bordi.
fn locate(g: &[f64], x: f64) -> (usize, f64) {
    let last = g.len() - 1;
    if x.is_nan() || x <= g[0] {
        return (0, 0.0);
    }
    if x >= g[last] {
        return (last - 1, 1.0);
    }
    let i = g.partition_point(|&v| v <= x) - 1;
    (i, (x - g[i]) / (g[i + 1] - g[i]))
}

impl TableAero {
    pub fn new(
        mach: Vec<f64>,
        aoa: Vec<f64>,
        ca: Vec<Vec<f64>>,
        cn: Vec<Vec<f64>>,
        xcp: Vec<Vec<f64>>,
    ) -> Result<Self, ConfigError> {
        check_grid("mach", &mach)?;
        check_grid("aoa", &aoa)?;
        check_table("ca", &ca, mach.len(), aoa.len())?;
        check_table("cn", &cn, mach.len(), aoa.len())?;
        check_table("xcp", &xcp, mach.len(), aoa.len())?;
        if (aoa[0] - 0.0).abs() > AOA_TOL || (aoa[aoa.len() - 1] - PI).abs() > AOA_TOL {
            return Err(ConfigError::Invalid(
                "griglia aoa: deve coprire esattamente [0, 180] gradi".into(),
            ));
        }
        if cn.iter().flatten().any(|&v| v < 0.0) {
            return Err(ConfigError::Invalid(
                "tabella cn: ogni valore deve essere >= 0 (la forza normale e' sempre                  opposta alla velocita' trasversale)"
                    .into(),
            ));
        }
        Ok(Self {
            mach,
            aoa,
            ca,
            cn,
            xcp,
        })
    }

    fn interp(&self, t: &[Vec<f64>], i: usize, fm: f64, j: usize, fa: f64) -> f64 {
        let lo = t[i][j] * (1.0 - fa) + t[i][j + 1] * fa;
        let hi = t[i + 1][j] * (1.0 - fa) + t[i + 1][j + 1] * fa;
        lo * (1.0 - fm) + hi * fm
    }
}

impl Aero for TableAero {
    fn coeffs(&self, mach: f64, aoa_rad: f64) -> AeroCoeffs {
        let (i, fm) = locate(&self.mach, mach);
        let (j, fa) = locate(&self.aoa, aoa_rad);
        AeroCoeffs {
            ca: self.interp(&self.ca, i, fm, j, fa),
            cn: self.interp(&self.cn, i, fm, j, fa),
            xcp: self.interp(&self.xcp, i, fm, j, fa),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn table() -> TableAero {
        let mach = vec![0.0, 1.0, 2.0];
        let aoa = vec![0.0, PI / 2.0, PI];
        let ca = vec![
            vec![0.0, 1.0, 2.0],
            vec![1.0, 2.0, 3.0],
            vec![2.0, 3.0, 4.0],
        ];
        let cn = vec![vec![0.0; 3], vec![10.0; 3], vec![20.0; 3]];
        let xcp = vec![vec![5.0; 3]; 3];
        TableAero::new(mach, aoa, ca, cn, xcp).unwrap()
    }

    #[test]
    fn aero_table_interpolation() {
        let t = table();
        // esatto ai nodi
        let c = t.coeffs(1.0, PI / 2.0);
        assert_eq!((c.ca, c.cn, c.xcp), (2.0, 10.0, 5.0));
        // punto medio = media lineare dei 4 nodi
        let c = t.coeffs(0.5, PI / 4.0);
        assert!((c.ca - (0.0 + 1.0 + 1.0 + 2.0) / 4.0).abs() < 1e-12);
        assert!((c.cn - 5.0).abs() < 1e-12);
        // estremi finiti
        let c = t.coeffs(0.0, PI);
        assert!(c.ca.is_finite() && c.cn.is_finite() && c.xcp.is_finite());
        assert_eq!(c.ca, 2.0);
        // fuori griglia = bordo
        let c = t.coeffs(10.0, 5.0);
        assert_eq!((c.ca, c.cn), (4.0, 20.0));
        let c = t.coeffs(-1.0, -1.0);
        assert_eq!((c.ca, c.cn), (0.0, 0.0));
    }

    #[test]
    fn rejects_bad_grids() {
        let r = TableAero::new(
            vec![1.0, 0.0],
            vec![0.0, 1.0],
            vec![vec![0.0; 2]; 2],
            vec![vec![0.0; 2]; 2],
            vec![vec![0.0; 2]; 2],
        );
        assert!(r.is_err());
    }

    fn table_with(aoa: Vec<f64>, cn: Vec<Vec<f64>>) -> Result<TableAero, ConfigError> {
        let n = aoa.len();
        TableAero::new(
            vec![0.0, 1.0],
            aoa,
            vec![vec![0.0; n]; 2],
            cn,
            vec![vec![5.0; n]; 2],
        )
    }

    #[test]
    fn rejects_negative_cn() {
        let aoa = vec![0.0, PI / 2.0, PI];
        assert!(table_with(aoa.clone(), vec![vec![0.0, 1.5, 0.0]; 2]).is_ok());
        let r = table_with(aoa, vec![vec![0.0, 1.5, 0.0], vec![0.0, 1.5, -0.1]]);
        assert!(
            matches!(r, Err(ConfigError::Invalid(ref s)) if s.contains("cn")),
            "{r:?}"
        );
    }

    #[test]
    fn rejects_aoa_grid_not_spanning_0_180() {
        for aoa in [
            vec![0.0, PI / 2.0],
            vec![0.1, PI / 2.0, PI],
            vec![0.0, PI / 2.0, PI + 0.01],
        ] {
            let r = table_with(aoa.clone(), vec![vec![1.0; aoa.len()]; 2]);
            assert!(
                matches!(r, Err(ConfigError::Invalid(ref s)) if s.contains("aoa")),
                "{aoa:?}"
            );
        }
        // 180 gradi convertiti in radianti dal TOML sono accettati.
        let aoa = vec![0.0, 90.0_f64.to_radians(), 180.0_f64.to_radians()];
        assert!(table_with(aoa, vec![vec![1.0; 3]; 2]).is_ok());
    }
}
