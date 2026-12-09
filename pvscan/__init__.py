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

Design: notes/analysis_design_2026-12-09.txt.
"""
