import makePlotOfPS1MDFieldsClass as mpfc
import cantrips as can
import matplotlib.pyplot as plt
import numpy as np
import time

fit_id = 1
fit_comoving_density = 10
comoving_bin = 200
min_n_sn = 14
max_redshift = 0.8
randomize_all_sn = 0
hemisphere = ['both']
hemisphere = 'both'
angle_divs = 360
angle_slice = 1
init_comoving_bin_guess = 200
angular_scale_PS1MD = 3.3   #The angular scale of PS1 is 3.3 degree in diameter (see Abstract of: https://iopscience.iop.org/article/10.1088/0004-637X/745/1/42/pdf).
angular_scale_to_bin = angular_scale_PS1MD * 2
z_range = [-0.1, 3.0]
min_redshift = 0.01
n_mcmc_steps = 2000
overdensity_param = 200 #Delta, the fraction of background mass density that the average halo mass density must be
n_good_fits_to_show = 5
resid_profile_funct = 'exp_void'
do_randomization_by_field = 0
do_randomization_by_survey = 0
gal_dens_weighting = 0.0 #can be 0.5
save_plot = 1
n_grid_samples = [101, 31]
sn_data_type = 'pantheon_plus' #'pantheon_plus' #real - for old Pantheon data
zHD = 1 # Was 1 for old Pantheon data
#fit_params_file =  ('RandField' if do_randomization_by_field else 'RandSurvey' if do_randomization_by_survey else 'True') + 'PS1MDFieldFitter_field' + '_'.join([str(elem) for elem in field_ids])  + '_GalWeight0p' + str(int(10 * gal_dens_weighting)) + '_N' + str(fitter_id) + '.csv'
#plot_file_name = ('RandField' if do_randomization_by_field else 'RandSurvey' if do_randomization_by_survey else 'True') + 'PS1MDFieldFitter_' + sn_data_type + '_field' + '_'.join([str(elem) for elem in field_ids]) + '_GalWeight0p' + str(int(10 * gal_dens_weighting)) + 'z_range' + str(z_range[0]) + '_' + str(z_range[1]) +'_N' + str(fitter_id) + '.pdf'
sdssdir = '/Users/sashabrownsberger/Documents/Harvard/physics/stubbs/SNIsotropyProject/SDSSGalaxies/'

fulldata_fastRead = can.readInColumnsToList('SDSS_fullCoverage_SDSSGals_pzAll.csv', sdssdir, delimiter = ',', n_ignore = 2, all_np_readable = 1)

field_plotter = mpfc.PanStarsFieldManager(1, full_sdss_gal_data_file = 'SDSS_fullCoverage_SDSSGals_pzAll.csv', preloaded_sdss_gals = fulldata_fastRead, gal_dens_weighting = gal_dens_weighting, z_range = z_range, sn_data_type = sn_data_type, zHD = zHD, cutoff_radius_Mpc = init_comoving_bin_guess, NFW_overdensity_param = overdensity_param, resid_from_grav = 0, resid_from_vel = 1, resid_profile_funct = resid_profile_funct, randomize_all_sn = randomize_all_sn, randomized_sn_number = (fit_id if randomize_all_sn else 0), n_mcmc_steps = n_mcmc_steps, hemisphere = hemisphere, angle_divs = angle_divs, angle_slice = angle_slice, angular_scale_to_bin = angular_scale_to_bin )

best_fit_1 = [0.315, 50.8, -36, -93.1, 2.03] # z,  RA, Dec, delta0, log10rs
best_fit_2 = [0.248, 345.1, -6.2, 59100, 1.65]
best_fit_by_eye = [0.270, 54, -28, 10, 2]

best_fits_init = [best_fit_1, best_fit_2, best_fit_by_eye]
best_fits = [[] for fit in best_fits_init]
best_fits_stats = [[] for fit in best_fits_init]

nearby_sn_indeces = [field_plotter.getSNWithinComovingDistance(fit[0], [fit[1], fit[2]], comoving_bin) for fit in best_fits_init]

for i in range(len(best_fits_init)):
    fit = best_fits_init[i]
    print ('fit = ' + str(fit))
    seed_redshift, shell_coord, delta0, log10rs = [fit[0], [fit[1], fit[2]], fit[3], fit[4]]
    start = time.time()
    fit_data = field_plotter.doSingleFitAroundCoord(seed_redshift, shell_coord, min_n_sn, angular_scale = None, comoving_bin = comoving_bin, init_guess = [0.0] + [delta0, log10rs], method = 'BFGS', print_params = 1)
    end = time.time()
    print ('Took ' + str(end - start) + 's')
    print ('fit_data = ' + str(fit_data))
    best_fits[i] = fit_data[0]
    best_fits_stats[i] = fit_data[1:]
    best_fits[i][1] = best_fits_init[i][1]
    best_fits[i][2] = best_fits_init[i][2]

refit_fits = [[] for fit in best_fits]
refit_stats = [[] for fit in best_fits_init]

for i in range(len(best_fits)):
    fit = best_fits[i]
    print ('fit = ' + str(fit))
    mu_offset, seed_redshift, shell_coord, delta0, log10rs = [fit[3], fit[0], [fit[1], fit[2]], 0, 2]
    fit_data = field_plotter.doSingleFitAroundCoord(seed_redshift, shell_coord, min_n_sn, angular_scale = None, comoving_bin = comoving_bin, init_guess = [mu_offset, delta0, log10rs], method = 'BFGS', print_params = 1)
    print ('fit_data = ' + str(fit_data))
    refit_fits[i] = fit_data[0]
    refit_stats[i] = fit_data[1:]
    refit_fits[i][1] = best_fits[i][1]
    refit_fits[i][2] = best_fits[i][2]

f, axarr = plt.subplots(2,3)
for i in range(len(best_fits)):
   best_fit = best_fits[i]
   refit_fit = refit_fits[i]
   sn = nearby_sn_indeces[i]
   zs = [field_plotter.all_zs[j] for j in sn]
   RAs = [field_plotter.all_RAs[j] for j in sn]
   Decs = [field_plotter.all_Decs[j] for j in sn]
   muDiffs = [field_plotter.all_muResids[j] for j in sn]
   muErrs = [field_plotter.all_mu_errs[j] for j in sn]
   colors = [field_plotter.all_plot_colors[j] for j in sn]
   axarr[0, i].scatter(zs, muDiffs, c = colors)
   axarr[0, i].errorbar(zs, muDiffs, yerr = muErrs, fmt = 'none', ecolor = colors)
   axarr[1, i].scatter(zs, muDiffs, c = colors)
   axarr[1, i].errorbar(zs, muDiffs, yerr = muErrs, fmt = 'none', ecolor = colors)
   best_fitted_resids = field_plotter.muDiff_of_z_funct(zs, RAs, Decs, zs, RAs, Decs, muDiffs, muErrs, [best_fit[1], best_fit[2]], [best_fit[0], 0.0, 0.0, best_fit[4], best_fit[5]]) + best_fit[3]
   axarr[0, i].scatter(zs, best_fitted_resids, c = 'k', marker = 'x')
   refitted_resids = field_plotter.muDiff_of_z_funct(zs, RAs, Decs, zs, RAs, Decs, muDiffs, muErrs, [refit_fit[1], refit_fit[2]], [refit_fit[0], 0.0, 0.0, refit_fit[4], refit_fit[5]]) + refit_fit[3]
   refitted_resids_noMuOffset = field_plotter.muDiff_of_z_funct(zs, RAs, Decs, zs, RAs, Decs, muDiffs, muErrs, [refit_fit[1], refit_fit[2]], [refit_fit[0], 0.0, 0.0, refit_fit[4], refit_fit[5]]) + 0.0
   axarr[1, i].scatter(zs, refitted_resids, c = 'k', marker = 'x')
   axarr[1, i].scatter(zs, refitted_resids_noMuOffset, c = 'r', marker = 'x')
   axarr[0, i].text(0.1, 0.8, r'$\chi^2/\chi^2_0$ = ' + str(can.round_to_n(best_fits_stats[i][0] /best_fits_stats[i][1]  , 5)), transform=axarr[0, i].transAxes)
   axarr[1, i].text(0.1, 0.8, r'$\chi^2/\chi^2_0$ = ' + str(can.round_to_n(refit_stats[i][0] /refit_stats[i][1]  , 5)), transform=axarr[1, i].transAxes)
   print ('For i = ' + str(i) + ': ')
   print (r'$\Delta \mu^2/\sigma ^ 2$ BEFORE fit = ' )
   print (np.array(muDiffs) ** 2 / np.array(muErrs) ** 2)
   print (r'And $\Delta \mu^2/\sigma ^ 2$ AFTER fit = ' )
   print ((np.array(refitted_resids) - np.array(muDiffs)) ** 2 / (np.array(muErrs) ** 2))
   print ('With sums (before and after of): ')
   print (str(np.sum((np.array(muDiffs) ** 2 / (np.array(muErrs) ** 2))) ) + '    /////    ' + str(np.sum((np.array(refitted_resids_noMuOffset) ** 2 / np.array(muErrs) ** 2)) ) )
   rchisqr = np.sum((np.array(refitted_resids) - np.array(muDiffs)) ** 2 / (np.array(muErrs) ** 2)) /(len(sn) - 3)
   rchisqr_null = np.sum(np.array(muDiffs) ** 2 / (np.array(muErrs) ** 2)) /(len(sn))
   print (r'With $\chi^2_\nu$ and $\chi^2_{\nu, 0}$ of: ')
   print (str(rchisqr) + '     //////    ' + str(rchisqr_null))
   print ('Compare to best fit stats from code: ')
   print (str(refit_stats[i][0]) + '   /////   '  + str(refit_stats[i][1] ))


plt.show()

field1_params_to_test = [[z, 54, -28, 0, 2] for z in np.arange(0.21, 0.311, 0.01)]
nearby_sn_indeces = [field_plotter.getSNWithinComovingDistance(fit[0], [fit[1], fit[2]], comoving_bin) for fit in field1_params_to_test]
field1_fits = [[] for fit in field1_params_to_test]
field1_fit_stats = [[] for fit in field1_params_to_test]

for i in range(len(field1_params_to_test)):
    start = time.time()
    fit = field1_params_to_test [i]
    print ('fit = ' + str(fit))
    mu_offset, seed_redshift, shell_coord, delta0, log10rs = [fit[3], fit[0], [fit[1], fit[2]], 0, 2]
    fit_data = field_plotter.doSingleFitAroundCoord(seed_redshift, shell_coord, min_n_sn, angular_scale = None, comoving_bin = comoving_bin, init_guess = [mu_offset, delta0, log10rs], method = 'BFGS', print_params = 0)
    print ('fit_data = ' + str(fit_data))
    if fit_data == None:
        fit_data = [fit + [0.0], []]
        field1_fits[i] = fit + [0.0]
        field1_fit_stats [i] = []
    else:
        field1_fits[i] = fit_data[0]
        field1_fit_stats [i] = fit_data[1:]
    print ('field1_fits[i] = ' + str(field1_fits[i] ))
    print ('Here 1')
    field1_fits[i][1] = fit[1]
    print ('Here 2')
    field1_fits[i][2] = fit[2]
    end = time.time()
    print ('Took ' + str(end - start) + 's')

n_rows = 3
f, axarr = plt.subplots(n_rows, int(np.ceil(len(field1_params_to_test) / n_rows)), squeeze = False)
for i in range(len(field1_params_to_test)):
   print (' i = ' + str(i))
   row = i % n_rows
   col = i // n_rows
   ax = axarr[row, col]
   fit = field1_fits[i]
   stats = field1_fit_stats[i]
   print ('fit = ' + str(fit))
   print ('stats = ' + str(stats))
   sn = nearby_sn_indeces[i]
   zs = [field_plotter.all_zs[j] for j in sn]
   RAs = [field_plotter.all_RAs[j] for j in sn]
   Decs = [field_plotter.all_Decs[j] for j in sn]
   muDiffs = [field_plotter.all_muResids[j] for j in sn]
   muErrs = [field_plotter.all_mu_errs[j] for j in sn]
   colors = [field_plotter.all_plot_colors[j] for j in sn]
   ax.scatter(zs, muDiffs, c = colors)
   ax.errorbar(zs, muDiffs, yerr = muErrs, fmt = 'none', ecolor = colors)
   fitted_resids = field_plotter.muDiff_of_z_funct(zs, RAs, Decs, zs, RAs, Decs, muDiffs, muErrs, [fit[1], fit[2]], [fit[0], 0.0, 0.0, fit[7], fit[8]]) + fit[6]
   #fitted_resids = field_plotter.muDiff_of_z_funct(zs, RAs, Decs, zs, RAs, Decs, muDiffs, muErrs, [fit[1], fit[2]], [fit[0], 0.0, 0.0, fit[6], fit[7]]) + 0.0
   ax.scatter(zs, fitted_resids, c = 'k', marker = 'x')
   #refitted_resids = field_plotter.muDiff_of_z_funct(zs, RAs, Decs, zs, RAs, Decs, muDiffs, muErrs, [refit_fit[1], refit_fit[2]], [refit_fit[0], 0.0, 0.0, refit_fit[4], refit_fit[5]]) + refit_fit[3]
   #refitted_resids_noMuOffset = field_plotter.muDiff_of_z_funct(zs, RAs, Decs, zs, RAs, Decs, muDiffs, muErrs, [refit_fit[1], refit_fit[2]], [refit_fit[0], 0.0, 0.0, refit_fit[4], refit_fit[5]]) + 0.0
   if len(stats) > 0:
       print ('stats = ' + str(stats))
       ax.text(0.1, 0.8, r'$\chi^2/\chi^2_0$ = ' + str(can.round_to_n(stats[0] /stats[1]  , 5)), transform=ax.transAxes)
   #print ('For i = ' + str(i) + ': ')
   #print (r'$\Delta \mu^2/\sigma ^ 2$ BEFORE fit = ' )
   #print (np.array(muDiffs) ** 2 / np.array(muErrs) ** 2)
   #print (r'And $\Delta \mu^2/\sigma ^ 2$ AFTER fit = ' )
   #print ((np.array(refitted_resids) - np.array(muDiffs)) ** 2 / (np.array(muErrs) ** 2))
   #print ('With sums (before and after of): ')
   #print (str(np.sum((np.array(muDiffs) ** 2 / (np.array(muErrs) ** 2))) ) + '    /////    ' + str(np.sum((np.array(refitted_resids_noMuOffset) ** 2 / np.array(muErrs) ** 2)) ) )
   #rchisqr = np.sum((np.array(refitted_resids) - np.array(muDiffs)) ** 2 / (np.array(muErrs) ** 2)) /(len(sn) - 3)
   #rchisqr_null = np.sum(np.array(muDiffs) ** 2 / (np.array(muErrs) ** 2)) /(len(sn))
   #print (r'With $\chi^2_\nu$ and $\chi^2_{\nu, 0}$ of: ')
   #print (str(rchisqr) + '     //////    ' + str(rchisqr_null))
   #print ('Compare to best fit stats from code: ')
   #print (str(refit_stats[i][0]) + '   /////   '  + str(refit_stats[i][1] ))


plt.show()

echo "here1"
export PYTHONPATH="/n/home09/sashabrownsberger/python_scripts/SNIsotropy/"
echo "here2"
module load Anaconda3/2020.11
#conda create -n AnPy3
#source activate AnPy3
#pip install pyastronomy
#pip install photutils
echo "here3"
fitter_id=200
comoving_density=100
comoving_bin=100
min_n_sn=14
max_redshift=0.8
rand=1
hemisphere=both
angles_div=360
angle_slice=8
python /n/home09/sashabrownsberger/python_scripts/SNIsotropy/makePlotOfPS1MDFieldsClass.py $fitter_id $comoving_density $comoving_bin $min_n_sn $max_redshift $rand $hemisphere $angles_div $angle_slice
echo "here4"
