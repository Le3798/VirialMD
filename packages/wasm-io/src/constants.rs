//! Frozen CODATA 2018 / GROMACS canonical physical constants and LAMMPS I/O boundary conversions.
//! Matches ARCHITECTURE.md Section 3.

pub const KB_KJ_MOL_K: f64 = 0.008_314_462_618;
pub const COULOMB_CONST_KJ_NM_MOL_E2: f64 = 138.935_457_644;
pub const PRESSURE_FAC_BAR_PER_KJ_MOL_NM3: f64 = 16.605_390_671_7;

pub const LAMMPS_REAL_LENGTH_NM_PER_A: f64 = 0.1;
pub const LAMMPS_REAL_TIME_PS_PER_FS: f64 = 0.001;
pub const LAMMPS_REAL_ENERGY_KJ_PER_KCAL: f64 = 4.184;
pub const LAMMPS_REAL_VELOCITY_NM_PS_PER_A_FS: f64 = 100.0;
pub const LAMMPS_REAL_PRESSURE_BAR_PER_ATM: f64 = 1.013_25;

pub const LAMMPS_METAL_LENGTH_NM_PER_A: f64 = 0.1;
pub const LAMMPS_METAL_TIME_PS_PER_PS: f64 = 1.0;
pub const LAMMPS_METAL_ENERGY_KJ_PER_EV: f64 = 96.485_332_123_3;
pub const LAMMPS_METAL_VELOCITY_NM_PS_PER_A_PS: f64 = 0.1;
pub const LAMMPS_METAL_PRESSURE_BAR_PER_BAR: f64 = 1.0;

pub const DEG_TO_RAD: f64 = std::f64::consts::PI / 180.0;
