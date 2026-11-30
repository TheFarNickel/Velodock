#[derive(Debug, Clone, Copy)]
pub struct Spring {
    pub value: f64,
    pub velocity: f64,
    pub target: f64,
    pub stiffness: f64,
    pub damping: f64,
}

impl Spring {
    pub fn new(initial: f64, stiffness: f64, damping: f64) -> Self {
        Self {
            value: initial,
            velocity: 0.0,
            target: initial,
            stiffness,
            damping,
        }
    }

    pub fn snap(&mut self, value: f64) {
        self.value = value;
        self.target = value;
        self.velocity = 0.0;
    }

    pub fn step(&mut self, dt: f64) {
        if !self.target.is_finite() {
            return;
        }
        if !self.value.is_finite() || !self.velocity.is_finite() {
            self.snap(self.target);
            return;
        }
        if !dt.is_finite() || dt <= 0.0 {
            return;
        }

        let dt = dt.min(0.05);
        let k = self.stiffness;
        let c = self.damping.max(0.0);

        if !k.is_finite() || !c.is_finite() || k <= 0.0 {
            self.snap(self.target);
            return;
        }

        let x0 = self.value - self.target;
        let v0 = self.velocity;
        let omega0 = k.sqrt();
        let zeta = c / (2.0 * omega0);

        let (x_new, v_new) = if zeta < 1.0 - 1e-6 {
            let alpha = zeta * omega0;
            let omega_d = omega0 * (1.0 - zeta * zeta).sqrt();
            let decay = (-alpha * dt).exp();
            let (sin_t, cos_t) = (omega_d * dt).sin_cos();
            let a = x0;
            let b = (v0 + alpha * x0) / omega_d;
            let x = decay * (a * cos_t + b * sin_t);
            let v = decay * ((b * omega_d - a * alpha) * cos_t - (a * omega_d + b * alpha) * sin_t);
            (x, v)
        } else if zeta > 1.0 + 1e-6 {
            let s = omega0 * (zeta * zeta - 1.0).sqrt();
            let r1 = -zeta * omega0 + s;
            let r2 = -zeta * omega0 - s;
            let c1 = (v0 - r2 * x0) / (r1 - r2);
            let c2 = x0 - c1;
            let e1 = (r1 * dt).exp();
            let e2 = (r2 * dt).exp();
            let x = c1 * e1 + c2 * e2;
            let v = c1 * r1 * e1 + c2 * r2 * e2;
            (x, v)
        } else {
            let decay = (-omega0 * dt).exp();
            let a = x0;
            let b = v0 + omega0 * x0;
            let x = decay * (a + b * dt);
            let v = decay * (b - omega0 * (a + b * dt));
            (x, v)
        };

        self.value = self.target + x_new;
        self.velocity = v_new;

        if !self.value.is_finite() || !self.velocity.is_finite() || self.is_settled() {
            self.snap(self.target);
        }
    }

    pub fn is_settled(&self) -> bool {
        (self.target - self.value).abs() < 0.001 && self.velocity.abs() < 0.001
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn spring_converges_and_survives_lag_spike() {
        let mut s = Spring::new(0.0, 280.0, 26.0);
        s.target = 1.0;
        s.step(5.0);
        assert!(s.value.is_finite() && s.value < 2.0);
        for _ in 0..240 {
            s.step(1.0 / 60.0);
        }
        assert!(s.is_settled());
        assert!((s.value - 1.0).abs() < 0.002);
    }

    #[test]
    fn spring_stays_stable_under_sustained_heavy_load_low_fps() {
        // Test stiffness/damping combinations produced by DockPhysics::set_tuning
        // across smoothness in [0.3, 1.0] under sustained low FPS (dt >= 33ms).
        let cases = [
            // (base_k, damp_ratio, smoothness)
            (520.0_f64, 0.98_f64, 1.0_f64), // default pointer_spring
            (520.0, 0.98, 0.7),             // snappy pointer_spring
            (520.0, 0.98, 0.3),             // snappy pointer_spring
            (520.0, 0.98, 0.05),            // ultra-snappy pointer_spring (UI = 5)
            (320.0, 0.94, 0.3),             // snappy icon scale spring
            (320.0, 0.94, 0.05),            // ultra-snappy icon scale spring (UI = 5)
            (210.0, 0.96, 0.3),             // snappy reveal_spring
            (210.0, 0.96, 0.05),            // ultra-snappy reveal_spring (UI = 5)
            (240.0, 0.56, 0.3),             // underdamped hover_angle spring
            (400.0, 1.0, 0.5),              // critically damped spring
            (400.0, 1.5, 0.5),              // overdamped spring
        ];

        for (base_k, damp_ratio, smoothness) in cases {
            let k = base_k / smoothness;
            let c = 2.0 * k.sqrt() * damp_ratio;
            for &dt in &[0.033, 0.05, 0.25] {
                let mut s = Spring::new(1.0, k, c);
                s.target = 1.65;
                for frame in 0..120 {
                    s.step(dt);
                    assert!(
                        s.value.is_finite() && s.velocity.is_finite(),
                        "non-finite at frame {frame} (k={k:.1}, c={c:.1}, dt={dt})"
                    );
                    assert!(
                        s.value >= 0.5 && s.value <= 2.2,
                        "blew up to {} at frame {frame} (k={k:.1}, c={c:.1}, dt={dt})",
                        s.value
                    );
                }
                assert!(
                    s.is_settled() && (s.value - 1.65).abs() < 0.002,
                    "did not settle: val={} vel={} (k={k:.1}, c={c:.1}, dt={dt})",
                    s.value,
                    s.velocity
                );
            }
        }
    }

    #[test]
    fn spring_is_framerate_independent_and_recovers_from_nan() {
        let mut fine = Spring::new(0.0, 520.0, 2.0 * 520.0_f64.sqrt() * 0.98);
        let mut coarse = fine;
        fine.target = 1.0;
        coarse.target = 1.0;

        for _ in 0..4 {
            fine.step(0.008);
        }
        coarse.step(0.032);
        assert!(
            (fine.value - coarse.value).abs() < 1e-6,
            "fine={} vs coarse={}",
            fine.value,
            coarse.value
        );

        let mut broken = Spring::new(f64::NAN, 320.0, 28.0);
        broken.target = 1.0;
        broken.velocity = f64::INFINITY;
        broken.step(0.016);
        assert_eq!(broken.value, 1.0);
        assert_eq!(broken.velocity, 0.0);
    }
}
