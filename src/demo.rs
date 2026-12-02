//! The demo data: a seeded synthetic dryer with a planted, known relationship.
//!
//! Five measurements drive the moisture left in the product; a sixth column
//! is pure noise and carries no information. `moisture_pct` follows a known
//! curve plus measurement noise, and `quality` is its "wet" / "ok" label.

use std::path::{Path, PathBuf};

use plantbench::table::format_timestamp;

pub const FILE_NAME: &str = "fit2st-demo.csv";
pub const ROWS: usize = 3000;
/// 2026-03-02 06:00:00 UTC.
const START: f64 = 1_772_431_200.0;
/// Moisture above this many percent is labelled "wet".
pub const WET_ABOVE: f64 = 4.5;

/// Small deterministic generator (splitmix64).
struct Rng(u64);

impl Rng {
    fn uniform(&mut self) -> f64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        (z >> 11) as f64 * (1.0 / 9_007_199_254_740_992.0)
    }

    /// Approximately normal, mean 0 and standard deviation 1 (sum of twelve uniforms).
    fn normal(&mut self) -> f64 {
        (0..12).map(|_| self.uniform()).sum::<f64>() - 6.0
    }
}

/// The planted relationship, without noise: moisture in percent from the
/// outlet temperature, feed rate, air flow and ambient humidity.
pub fn true_moisture(outlet: f64, feed: f64, air: f64, humidity: f64) -> f64 {
    2.2 + 11.0 * (-(outlet - 60.0) / 10.0).exp() * (feed / 60.0) + 0.045 * (humidity - 55.0)
        - 0.0021 * (air - 1000.0)
}

/// The whole demo file as text.
pub fn generate() -> String {
    let mut rng = Rng(42);
    let mut out = String::from(
        "timestamp,inlet_temp_c,outlet_temp_c,air_flow_m3h,feed_rate_kgh,humidity_pct,sensor_noise,moisture_pct,quality\n",
    );
    for i in 0..ROWS {
        let t = i as f64;
        let inlet = 170.0 + 4.0 * (t / 260.0).sin() + 8.0 * rng.normal();
        let air = 1000.0 + 40.0 * (t / 410.0 + 1.0).sin() + 90.0 * rng.normal();
        let feed = 60.0 + 4.0 * (t / 330.0 + 2.0).sin() + 9.0 * rng.normal();
        let humidity = 55.0 + 5.0 * (t / 700.0 + 0.5).sin() + 12.0 * rng.normal();
        let outlet = 78.0 + 0.28 * (inlet - 170.0) - 0.35 * (feed - 60.0)
            + 0.012 * (air - 1000.0)
            + 0.8 * rng.normal();
        let noise = rng.normal();
        let moisture = true_moisture(outlet, feed, air, humidity) + 0.2 * rng.normal();
        let label = if moisture > WET_ABOVE { "wet" } else { "ok" };
        out.push_str(&format!(
            "{},{inlet:.2},{outlet:.2},{air:.1},{feed:.2},{humidity:.1},{noise:.3},{moisture:.3},{label}\n",
            format_timestamp(START + 60.0 * t)
        ));
    }
    out
}

/// Writes the demo file into `dir` and returns its path.
pub fn write_demo(dir: &Path) -> Result<PathBuf, String> {
    let path = dir.join(FILE_NAME);
    std::fs::write(&path, generate())
        .map_err(|e| format!("could not write {}: {e}", path.display()))?;
    Ok(path)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_generator_is_deterministic_and_matches_the_kernel_fixture() {
        assert_eq!(generate(), generate());
        let fixture = include_str!("../tests/data/fit2st-demo.csv");
        assert_eq!(
            generate(),
            fixture,
            "tests/data/fit2st-demo.csv is out of date"
        );
    }

    #[test]
    fn the_file_has_the_planted_columns_and_both_labels() {
        let text = generate();
        assert_eq!(text.lines().count(), ROWS + 1);
        assert!(text.lines().next().unwrap().contains("sensor_noise"));
        assert!(text.contains(",wet\n") && text.contains(",ok\n"));
    }
}
