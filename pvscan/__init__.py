"""
pvscan: search for, and constrain, cosmic structures using SN Ia peculiar
velocities.

Modules
  cosmology    flat LCDM background, growth, distance and delta-mu relations
  powerspec    linear matter power spectrum (Eisenstein & Hu 1998, no-wiggle)
  velcov       LCDM line-of-sight velocity covariance between SNe
  data         Pantheon+ loading, residuals, covariance assembly
  profiles     compensated (and test) density profiles in linear theory
  templates    predicted delta-mu patterns (per unit amplitude) for trial structures
  scan         analytic-amplitude template scan (sensitivity, best fit, dchi^2)
  mocks        LCDM Gaussian mocks, shuffles and injections
  injection    linear and exact-kinematics (self-consistent z_cos) signal injection
  nonlinear    exact spherical collapse in LCDM: nonlinear velocity factor g(dbar, z)
  phenom       high-z phenomenological glitch templates (blip / wiggle, local / global),
               velocity equivalents and LCDM rarity

Design: notes/analysis_design_2026-12-09.txt.
"""
