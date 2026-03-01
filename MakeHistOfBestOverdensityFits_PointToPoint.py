import cantrips as can
import numpy as np
import matplotlib.pyplot as plt
import scipy
import scipy.stats
import sys
import makePlotOfPS1MDFieldsClass as mpfc
import ProbabilityTools as pt
import loadSN as lsn

def determineMostExcursiveFit(array_of_fits, cdfs, fit_indeces = None, verbose = 0, fitted_params = None):
    if fit_indeces == None:
        fit_indeces = list(range(len(array_of_fits)))
    #probs = [cdfs[i](array_of_fits[i]) for i in range(len(array_of_fits))]
    #print ('array_of_fits = ' + str(array_of_fits))
    probs = [cdfs[i](array_of_fits[fit_indeces[i]]) for i in range(len(fit_indeces))]
    if np.any(np.isnan(probs)):
        bad_indeces = np.argwhere(np.isnan(probs))
        print (bad_indeces)
        for index in bad_indeces:
            i = index[0]
            print ('i = ' + str(i))
            print ('cdfs[i] = ' + str(cdfs[i]))
            if not(fitted_params is None):
                print ('fitted_params[i] = ' + str(fitted_params[i]))
            print('fit_indeces[i] = ' + str(fit_indeces[i]))
            print('array_of_fits[fit_indeces[i] = ' + str(array_of_fits[fit_indeces[i]] ))
            print ('cdfs[i](array_of_fits[fit_indeces[i]]) = ' + str(cdfs[i](array_of_fits[fit_indeces[i]])))
            print ('pt.reverseChiSquareCDF(np.array(array_of_fits[fit_indeces[i]]), 10 ** fitted_params[i][0], 2, 1.0018674136321195) = ' + str(pt.reverseChiSquareCDF(np.array(array_of_fits[fit_indeces[i]]), 10 ** fitted_params[i][0], 2, 1.0018674136321195)))
    least_likely_fit_index = np.argmin(probs)
    least_likely_fit = probs[least_likely_fit_index]
    #least_likely_fit_index = fit_indeces[least_likely_fit_index]
    return [least_likely_fit_index, least_likely_fit]

def skew_normal_fit_funct(params, data, verbose = 0, lower_lim_prob = 10e-6):
    print ('params = ' + str(params))
    data_probs = scipy.stats.skewnorm.pdf(data, params[2], loc = params[0], scale = abs(params[1]))
    data_probs = np.where(data_probs > lower_lim_prob, data_probs, lower_lim_prob)
    data_log_probs= np.log10(data_probs)
    if np.isnan(data_log_probs).any():
        print ('params = ' + str(params))
        print ('data = ' + str(data))
        print ('data_log_probs = ' + str(data_log_probs))
    result = -np.sum(data_log_probs)
    if verbose:
        print ('params = ' + str(params) + ' => ' + str(result))
    return result

def pdf_fit_funct(params, data, verbose = 0, lower_lim_prob = 10e-6, fit_type = 'skew_gauss'):
    if fit_type == 'cust_chi_square':
        data_probs = pt.reverseChiSquarePDF(data, *params, verbose = verbose)
    else:
        data_probs = scipy.stats.norm.pdf(data, params[0], abs(params[1]))
    data_probs = np.where(data_probs > lower_lim_prob, data_probs, lower_lim_prob)
    data_log_probs= np.log10(data_probs)
    if np.isnan(data_log_probs).any():
        print ('params = ' + str(params))
        print ('data = ' + str(data))
        print ('data_log_probs = ' + str(data_log_probs))
    result = -np.sum(data_log_probs)
    if verbose:
        print ('params = ' + str(params) + ' => ' + str(result))
    return result

def fitCustChiSquareToData(data_arr, fixed_params, verbose = 0, init_guess = None, tol = 10e-8):
    """
    We fit a warped chi square distribution to the data.  Note it has only
    one free parameter, with two that are specified.
    """
    if init_guess == None:
        init_guess = [1000]
    loaded_funct = lambda log10a: pdf_fit_funct([10.0 ** log10a] + fixed_params, data_arr, verbose = verbose, fit_type = 'cust_chi_square')
    #fit = scipy.optimize.minimize_scalar(loaded_funct, init_guess, tol = tol)
    fit = scipy.optimize.minimize_scalar(loaded_funct, tol = tol, method = 'bounded', bounds = [0.1, 10])
    fitted_params = [fit['x']]
    if np.isnan(fit['x']).any():
        print ('fit = ' + str(fit))
        print ('mean_guess = ' + str(mean_guess))
        print ('std_guess = ' + str(std_guess))
        print ('data_arr = ' + str(data_arr))
        plt.hist(data_arr)
        plt.show()
        sys.exit()
    #print ('fit = ' + str(fit))
    return fitted_params

def fitGaussianPDFToData(data_arr, verbose = 0, init_guess = None, tol = 10e-8):
    """
    We fit a Gaussian distribution to discretly sample data
    properly (no binning) - optimize the product of the data,
    given the PDF.
    """
    if init_guess == None:
        mean_guess = np.mean(data_arr)
        std_guess = np.std(data_arr)
        skew_guess = 0.1
        init_guess = [mean_guess, std_guess, skew_guess ]
    loaded_norm_funct = lambda params: pdf_fit_funct(params, data_arr, verbose= verbose)
    norm_fit = scipy.optimize.minimize(loaded_norm_funct, init_guess, tol = tol)
    loaded_skew_funct = lambda skew_params: pdf_fit_funct(norm_fit['x'] + skew_params, data_arr, verbose= verbose)
    fit = scipy.optimize.minimize(loaded_skew_funct, init_guess, tol = tol)
    #print ('fit = ' + str(fit))
    if np.isnan(fit['x']).any():
        print ('fit = ' + str(fit))
        print ('mean_guess = ' + str(mean_guess))
        print ('std_guess = ' + str(std_guess))
        print ('data_arr = ' + str(data_arr))
        plt.hist(data_arr)
        plt.show()
        sys.exit()
    #print ('fit = ' + str(fit))
    return fit['x']

def binomialLikelihood(prob, n_trials, n_positive):
    prob_one_config = prob ** n_positive * (1-prob) ** (n_trials - n_positive)
    n_identical = can.nChooser(n_trials, n_positive)
    prob_all_configs = n_identical * prob_one_config
    return prob_all_configs

def computeLikelihoodOfNullGivenTrials(n_trials, n_positive):
    normalization = scipy.integrate.quad(lambda p: binomialLikelihood(p, n_trials, n_positive), 0, 1)[0]
    overall_prob = scipy.integrate.quad(lambda p: binomialLikelihood(p, n_trials, n_positive) * p, 0, 1)[0] / normalization
    return overall_prob


if __name__ == "__main__":
    """
    Compare the distribution of fit improvements at every point.
    CODE ASSUMES ALL POINTS ARE ORDERED IDENTICALLY IN EACH FILE.
    This should happen automatically if exact same set of generating
    parameters are used, but should be checked by the user (i.e.,
    make sure the values in the first three columns of the loaded
    files match each other).
    """
    data_dir = '/Users/sashabrownsberger/Documents/Harvard/physics/stubbs/SNIsotropyProject/SNeFieldFits/'
    plot_dir = '/Users/sashabrownsberger/Documents/Harvard/physics/stubbs/SNIsotropyProject/plots/RandFits/'
    min_sn = 14
    grid_density = 10
    comoving_bin = 100
    col_fit_rchisqr = 9
    col_null_rchisqr = col_fit_rchisqr + 1
    col_z, col_RA, col_Dec = [0, 1, 2]
    z_cuts = [0.05, 0.5]
    zHD = 1
    pull_extinctions = 0
    all_sns = lsn.loadSN(1, ['all'], pull_extinctions = pull_extinctions, zHD = zHD)
    n_null_fit_params = len(all_sns) + 1 - 1
    n_fit_params = n_null_fit_params + 2

    rand_field_ids = [i  for i in range(1, 140)]
    #rand_field_ids = list(range(1,25)) + list(range(26,80))
    #rand_field_ids = list(range(22, 25))
    rand_files = ['OverdensityFit' + str(i) + '_MinNSN_' + str(min_sn) + '_GridDens_' + str(grid_density) + '_BinSize_' + str(comoving_bin) + '_Rand1_fits_unsorted.txt'  for i in rand_field_ids]
    n_rands = len(rand_files)
    real_file = 'OverdensityFit' + str(1) + '_MinNSN_' + str(min_sn) + '_GridDens_' + str(grid_density) + '_BinSize_' + str(comoving_bin) + '_Rand0_fits_unsorted.txt'
    real_file = 'OverdensityFit' + str(1) + '_MinNSN_' + str(min_sn) + '_GridDens_' + str(grid_density) + '_BinSize_' + str(comoving_bin) + '_Rand1_fits_unsorted.txt'
    rand_fit_improvements = [np.array(can.readInColumnsToList(rand_file, file_dir = data_dir, n_ignore = 4, convert_to_float = 1, delimiter = ', ', verbose = 0)[col_fit_rchisqr]) / np.array(can.readInColumnsToList(rand_file, file_dir = data_dir, n_ignore = 4, convert_to_float = 1, delimiter = ', ')[col_null_rchisqr]) for rand_file in rand_files]
    #rand_fit_improvements = [np.array(can.readInColumnsToList(rand_file, file_dir = data_dir, n_ignore = 4, convert_to_float = 1, delimiter = ', ', verbose = 0)[col_fit_rchisqr]) / 1.0 for rand_file in rand_files]
    real_fit_improvements = np.array(can.readInColumnsToList(real_file, file_dir = data_dir, n_ignore = 4, convert_to_float = 1, delimiter = ', ', verbose = 0)[col_fit_rchisqr]) / np.array(can.readInColumnsToList(real_file, file_dir = data_dir, n_ignore = 4, convert_to_float = 1, delimiter = ', ')[col_null_rchisqr])
    seed_zs = np.array(can.readInColumnsToList(real_file, file_dir = data_dir, n_ignore = 4, convert_to_float = 1, delimiter = ', ', verbose = 0)[col_z])
    #Check to make sure that the locations of the fits are the same.
    for i in range(len(rand_files)):
        rand_file = rand_files[i]
        new_fit_coord_cols = [can.readInColumnsToList(rand_file, file_dir = data_dir, n_ignore = 4, convert_to_float = 1, delimiter = ', ', verbose = 0)[col_z], can.readInColumnsToList(rand_file, file_dir = data_dir, n_ignore = 4, convert_to_float = 1, delimiter = ', ', verbose = 0)[col_RA], can.readInColumnsToList(rand_file, file_dir = data_dir, n_ignore = 4, convert_to_float = 1, delimiter = ', ', verbose = 0)[col_Dec]]
        if i != 0:
            for j in range(3):
                for k in range(len(new_fit_coord_cols[0])):
                    if new_fit_coord_cols[j][k] != fit_coord_cols[j][k]:
                        print ('rand_file = ' + str(rand_file))
                        #print ('new_fit_coord_cols = ' + str(new_fit_coord_cols))
                        print ('Issue: for ' + str(rand_field_ids [i]) + 'th rand file, element ' + str(j) + ' of coord at row ' + str(k) + ' does not match previous')
                        print (str(new_fit_coord_cols[j][k]) + ' != ' + str(fit_coord_cols[j][k]))
                        #print ('new_fit_coord_cols[j] = ' + str(new_fit_coord_cols[j]))
                        #print ('fit_coord_cols[j] = ' + str(fit_coord_cols[j]))
                        sys.exit()
        print ('Previous coords match current coords.')
        fit_coord_cols = new_fit_coord_cols

    n_fit_points = len(real_fit_improvements)
    start_fit_index = 0
    fit_indeces = np.array(list(range(start_fit_index, start_fit_index + n_fit_points)))
    seed_zs = seed_zs[start_fit_index:start_fit_index + n_fit_points]
    z_cut_indeces = fit_indeces[(seed_zs > z_cuts[0]) * (seed_zs < z_cuts[1])]
    fit_indeces = z_cut_indeces.tolist()

    #Now we need to cut down the original lists to just the indeces we want to consider
    fit_coord_cols = [[fit_coord_col[index] for index in fit_indeces] for fit_coord_col in fit_coord_cols]
    real_fit_improvements  = [real_fit_improvements [index] for index in fit_indeces]
    rand_fit_improvements = [[improve_arr[index] for index in fit_indeces] for improve_arr in rand_fit_improvements ]
    fit_indeces = list(range(len(fit_indeces)))
    #print ('fit_coords [z, RA, Dec]: ' )
    #for index in fit_indeces:
    #    print ([col[index] for col in fit_coord_cols])
    #Now at every location where we do a fit, we need to determine the
    #   distribution (currently assume Gaussian) that describes the statistic.
    #gauss_params_at_fit_points = [ [0.0, 0.0, 0.0] for j in fit_indeces ]
    custChiSqr_params_at_fit_points = [ [0.0] for j in fit_indeces ]
    #f, axarr = plt.subplots(5,2)
    for k in range(len(fit_indeces)):
        j = fit_indeces[k]
        if ((k - start_fit_index) % 100 == 0): print ('k = ' + str(k) + ' of ' + str(len(fit_indeces)))
        data_to_fit = [1.0 if (np.isinf(randomization[j]) or np.isnan(randomization[j])) else randomization[j] for randomization in rand_fit_improvements ]
        data_to_fit = np.array(data_to_fit)
        #print ('data_to_fit = ' + str(data_to_fit)  )
        #For fitting skewed gauss to data
        #init_guess = [np.mean(data_to_fit), np.std(data_to_fit), 0.0]
        #fitted_params = fitGaussianPDFToData(data_to_fit, verbose = 0)
        #if fitted_params[1] < 0:
        #    fitted_params[1] = abs(fitted_params[1])
        #gauss_params_at_fit_points[k] = fitted_params

        #For fitting custom chi square to data
        fitted_params = fitCustChiSquareToData(data_to_fit, [n_fit_params - n_null_fit_params, n_fit_params / n_null_fit_params], verbose = 0)
        custChiSqr_params_at_fit_points[k] = fitted_params

        if (k - start_fit_index) % 200 == 201:
            ax = axarr[(j - start_fit_index) % 5, (j - start_fit_index) // 5]
            print (data_to_fit)
            hist = ax.hist(data_to_fit)
            xs = hist[1]
            bins = hist[0]
            init_guess_gauss = scipy.stats.skewnorm.pdf(xs, init_guess[2], loc = init_guess[0], scale = init_guess[1])
            fitted_gauss = scipy.stats.skewnorm.pdf(xs, fitted_params[2], loc = fitted_params[0], scale = fitted_params[1])
            ax.plot(xs, init_guess_gauss / np.max(init_guess_gauss) * max(bins), c = 'r')
            ax.plot(xs, fitted_gauss / np.max(fitted_gauss) * max(bins), c = 'g', linestyle = '--')
    #plt.show()

    #Change from skewed gaussians to flipped, warped chi-square distributions.
    #gauss_cdfs = [ lambda xs, i = i: scipy.stats.skewnorm.cdf(xs, gauss_params_at_fit_points[i][2], loc = gauss_params_at_fit_points[i][0], scale = gauss_params_at_fit_points[i][1]) for i in range(len(fit_indeces)) ]
    #gauss_pdfs = [ lambda xs, i = i: scipy.stats.skewnorm.pdf(xs, gauss_params_at_fit_points[i][2], loc = gauss_params_at_fit_points[i][0], scale = gauss_params_at_fit_points[i][1]) for i in range(len(fit_indeces)) ]
    print ('custChiSqr_params_at_fit_points = ' + str(custChiSqr_params_at_fit_points))
    customChiSqrs_cdfs = [ lambda xs, i = i: pt.reverseChiSquareCDF(xs, 10 ** custChiSqr_params_at_fit_points[i][0], n_fit_params - n_null_fit_params, n_fit_params / n_null_fit_params) for i in range(len(fit_indeces)) ]
    customChiSqrs_pdfs = [ lambda xs, i = i: pt.reverseChiSquarePDF(xs, 10 ** custChiSqr_params_at_fit_points[i][0], n_fit_params - n_null_fit_params, n_fit_params / n_null_fit_params) for i in range(len(fit_indeces)) ]
    cdf_plots = []
    pdf_plots = []
    if 0:
        f, axarr = plt.subplots(1,2)
        for j in range(len(fit_indeces) - 1):
            xs = np.linspace(0.3, 0.7, 41)
            ax1 = axarr[0]
            ax2 = axarr[1]
            pdf1 = gauss_pdfs[j]
            cdf1 = gauss_cdfs[j]
            cdf_plots = cdf_plots + [ax1.plot(pdf1(xs))[0]]
            pdf_plots = pdf_plots + [ax2.plot(cdf1(xs) )[0]]
        ax1.legend(cdf_plots, [str(i + 1) for i in range(len(cdf_plots))])
        plt.show()
    #rand_most_excursives = [ 0.0 for randomization in rand_fit_improvements ]
    rand_most_excursives = [ 0.0 for randomization in rand_fit_improvements ]
    for i in range(n_rands):
        print ('i = ' + str(i) + ' of ' + str(n_rands))
        randomization = rand_fit_improvements[i]
        #rand_most_excursives[i] = determineMostExcursiveFit(randomization, customChiSqrs_cdfs, fit_indeces = fit_indeces, verbose = 0, fitted_params = gauss_params_at_fit_points)
        rand_most_excursives[i] = determineMostExcursiveFit(randomization, customChiSqrs_cdfs, fit_indeces = fit_indeces, verbose = 0, fitted_params = custChiSqr_params_at_fit_points)
    n_axarr_cols = int(np.sqrt(n_rands))
    n_axarr_rows = int(np.ceil(n_rands / n_axarr_cols))
    print ('[n_axarr_cols, n_axarr_rows] = ' + str([n_axarr_cols, n_axarr_rows] ))

    f, axarr = plt.subplots(n_axarr_cols, n_axarr_rows, squeeze = False, figsize = [10,10])
    for i in range(n_rands):
        print('[i % n_axarr_cols, i // n_axarr_cols] = ' + str([i % n_axarr_cols, i // n_axarr_cols]))
        ax = axarr[i % n_axarr_cols, i // n_axarr_cols]
        most_excursive = rand_most_excursives[i]
        #Because the minimum index stored here is just on the sub-array of points where the fit is
        # done, we need to move back up to the full list of fitted points.
        most_excursive_index = rand_most_excursives[i][0]
        print ('most_excursive_index = ' + str(most_excursive_index))
        print ('start_fit_index = ' + str(start_fit_index))
        print ('len(randomization) = ' + str(len(randomization) ))
        #most_excursive_dist = [randomization[most_excursive_index + start_fit_index] for randomization in rand_fit_improvements]
        most_excursive_dist = [randomization[most_excursive_index] for randomization in rand_fit_improvements]
        most_excursive_val = most_excursive_dist[i]

        hist = ax.hist(most_excursive_dist)
        xs = hist[1]
        bins = hist[0]
        #gauss_params = gauss_params_at_fit_points[most_excursive_index]
        #print ('gauss_params_params = ' + str(gauss_params_params))
        #fitted_hist = scipy.stats.skewnorm.pdf(xs, gauss_params[2], loc = gauss_params[0], scale = gauss_params[1])
        custChiSqr_params = custChiSqr_params_at_fit_points[most_excursive_index]
        print ('custChiSqr_params = ' + str(custChiSqr_params))
        fitted_hist = pt.reverseChiSquarePDF(xs, 10 ** custChiSqr_params[0], n_fit_params - n_null_fit_params, n_fit_params / n_null_fit_params)
        print ('most_excursive fit point = ' + str(most_excursive_index + start_fit_index))
        #fitted_hist_pdf = gauss_pdf(xs)
        ax.plot(xs, fitted_hist / np.max(fitted_hist) * max(bins), c= 'r' )
        plt.text(0.5, 0.9, 'P(most excursive) = ' + str(can.round_to_n(most_excursive[1], 3)), transform=ax.transAxes, horizontalalignment='center', fontsize = 6)
        #ax.plot(xs, fitted_hist_pdf / np.max(fitted_hist_pdf) * max(bins), c= 'g' , linestyle = '--')
        ax.axvline(most_excursive_val, c = 'r', linestyle = '--')
    plt.savefig(plot_dir + 'HistsOfMostExcursiveFitsForEachRandomization_From' + str(rand_field_ids[0]) + '_To' + str(rand_field_ids[1]) + 'zCut_' + str(z_cuts[0]) + '_' + str(z_cuts[1]) + '.png')
    plt.show()

    print ('len(rand_most_excursives) = ' + str(len(rand_most_excursives) ) )
    print ('rand_most_excursives = ' )
    print (rand_most_excursives )
    min_randomization_index = np.argmin([randomization[1] for randomization in rand_most_excursives])
    print ('min_randomization_index = ' + str(min_randomization_index))
    most_excursive_rand_index = fit_indeces[ rand_most_excursives[min_randomization_index][0] ]
    min_custChiSqr_params = custChiSqr_params_at_fit_points[most_excursive_rand_index]
    most_excursive_cdf = customChiSqrs_cdfs[most_excursive_rand_index]
    most_excursive_chi_sqr_ratio = rand_fit_improvements[min_randomization_index][most_excursive_rand_index]
    most_excursive_prob = most_excursive_cdf( most_excursive_chi_sqr_ratio)
    print ('most_excursive_rand_index = ' + str(most_excursive_rand_index))
    print ('most_excursive rand prob = ' + str(most_excursive_prob))
    print ('most_excursive_chi_sqr_ratio = ' + str(rand_fit_improvements[min_randomization_index][most_excursive_rand_index]) )
    print ('Distribution of chi sqr ratios:')
    print ([randomization[most_excursive_rand_index] for randomization in rand_fit_improvements])
    #print ('Skew norm fit params of point where most excursive rand fit is found: ' + str(gauss_params_at_fit_points[most_excursive_rand_index]))
    print ('Skew norm fit params of point where most excursive rand fit is found at a = ' + str(custChiSqr_params_at_fit_points[most_excursive_rand_index]))
    most_excursive_rand_coord = [ col[most_excursive_rand_index] for col in fit_coord_cols ]
    print ('most_excursive rand coords (z, RA, Dec) = ' + str(most_excursive_rand_coord) )
    most_excursive_rand_z_cut_sky = [ [col[index] for index in z_cut_indeces] for col in can.readInColumnsToList(rand_files[min_randomization_index], file_dir = data_dir, n_ignore = 4, convert_to_float = 1, delimiter = ', ', verbose = 0)]
    fit = [col[most_excursive_rand_index] for col in most_excursive_rand_z_cut_sky]
    print ('fit = ' + str(fit))
    read_in_galaxy_data = 0
    if read_in_galaxy_data:
        fulldata_fastRead = can.readInColumnsToList('SDSS_fullCoverage_SDSSGals_pzAll.csv', sdssdir, delimiter = ',', n_ignore = 2, all_np_readable = 1)
    else:
        fulldata_fastRead = None

    rand_field_plotter = mpfc.PanStarsFieldManager(1, full_sdss_gal_data_file = 'SDSS_fullCoverage_SDSSGals_pzAll.csv', preloaded_sdss_gals = fulldata_fastRead, gal_dens_weighting = 0.0, z_range = [-0.1, 3.0], sn_data_type = 'pantheon_plus', zHD = 1, cutoff_radius_Mpc = 200, NFW_overdensity_param = 200, resid_from_grav = 0, resid_from_vel = 1, resid_profile_funct = 'exp_void', randomize_all_sn = 1, randomized_sn_number = rand_field_ids[min_randomization_index], n_mcmc_steps = 500, hemisphere = 'both', angle_divs = 1, angle_slice = 1, angular_scale_to_bin = 3.3 * 2 )
    comoving_bin = 200
    nearby_sn_indeces = rand_field_plotter.getSNWithinComovingDistance(most_excursive_rand_coord[0], [most_excursive_rand_coord[1], most_excursive_rand_coord[2]], comoving_bin)
    zs = [rand_field_plotter.all_zs[j] for j in nearby_sn_indeces]
    RAs = [rand_field_plotter.all_RAs[j] for j in nearby_sn_indeces]
    Decs = [rand_field_plotter.all_Decs[j] for j in nearby_sn_indeces]
    muDiffs = [rand_field_plotter.all_muResids[j] for j in nearby_sn_indeces]
    muErrs = [rand_field_plotter.all_mu_errs[j] for j in nearby_sn_indeces]
    colors = [rand_field_plotter.all_plot_colors[j] for j in nearby_sn_indeces]
    fitted_resids = rand_field_plotter.muDiff_of_z_funct(zs, RAs, Decs, zs, RAs, Decs, muDiffs, muErrs, [fit[4], fit[5]], [fit[3], 0.0, 0.0, fit[7], fit[8]]) + fit[6]
    null_mu_offset = sum(np.array(muDiffs) / (np.array(muErrs) ** 2.0)) / sum(1 / (np.array(muErrs) ** 2.0))
    print ('null_mu_offset = ' + str(null_mu_offset) )
    null_resids = rand_field_plotter.muDiff_of_z_funct(zs, RAs, Decs, zs, RAs, Decs, muDiffs, muErrs, [fit[4], fit[5]], [fit[3], 0.0, 0.0, 0.0, fit[8]]) + null_mu_offset
    #fitted_resids = rand_field_plotter.muDiff_of_z_funct( zs, RAs, Decs, zs, RAs, Decs, muDiffs, muErrs, [fit[4], fit[5]], [fit[3], 0.0, 0.0, fit[6], fit[7]] ) + 0.0
    null_resids_chi_sqr = np.sum(((np.array(null_resids) - np.array(muDiffs)) ** 2) / np.array(muErrs) ** 2.0)
    fitted_resids_chi_sqr = np.sum(((np.array(fitted_resids) - np.array(muDiffs)) ** 2) / np.array(muErrs) ** 2.0)
    fitted_resids_chi_sqr = fitted_resids_chi_sqr / (len(muDiffs) - 3)
    null_resids_chi_sqr = null_resids_chi_sqr / (len(muDiffs) - 1)
    print ('fitted_resids_chi_sqr = ' + str(fitted_resids_chi_sqr))
    print ('null_resids_chi_sqr = ' + str(null_resids_chi_sqr))
    print ('Recalculated ratio: ' + str(fitted_resids_chi_sqr / null_resids_chi_sqr))
    rand_chi_sqr_ratio = fit[col_fit_rchisqr] / fit[col_null_rchisqr]
    rand_chi_sqr_ratio = fit[col_fit_rchisqr] / 1
    print ('rand_chi_sqr_ratio = ' + str(rand_chi_sqr_ratio))
    f, ax = plt.subplots(1,3, figsize = [12,3])
    ax0 = ax[0]
    hist = ax0.hist([randomization[most_excursive_rand_index] for randomization in rand_fit_improvements])
    xs = hist[1]
    bins = hist[0]
    print ('xs = ' + str(xs))
    print ('bins = ' + str(bins))
    ax0.axvline(rand_chi_sqr_ratio, c=  'r')
    fitted_hist = pt.reverseChiSquarePDF(xs, 10 ** min_custChiSqr_params[0], n_fit_params - n_null_fit_params, n_fit_params / n_null_fit_params)
    print ('fitted_hist = ' + str(fitted_hist))
    print ('most_excursive fit point = ' + str(most_excursive_index + start_fit_index))
    #fitted_hist_pdf = gauss_pdf(xs)
    ax0.plot(xs, fitted_hist / np.max(fitted_hist) * max(bins), c= 'r' )
    ax0.set_xlabel(r'$\chi^2_\nu / \chi^2_{\nu,0} $')
    ax0.set_ylabel('N rand-trials')
    ax1 = ax[1]
    ax1.scatter(zs, muDiffs, c = colors)
    ax1.errorbar(zs, muDiffs, yerr = muErrs, fmt = 'none', ecolor = colors)
    ax1.scatter(zs, fitted_resids, c = 'k', marker = 'x')
    ax1.text(0.5, 0.9, r'$P$(this fit) $ = $' + str(can.round_to_n(most_excursive_prob, 3)), transform=ax0.transAxes, horizontalalignment='center')
    ax1.set_xlabel('z')
    ax1.set_ylabel(r'$\Delta \mu (mag)$')
    ax2 = ax[2]
    ax2.scatter(RAs, Decs, c = colors)
    ax2.scatter(most_excursive_rand_coord[1], most_excursive_rand_coord[2], marker = 'x', c = 'k')
    ax2.set_xlabel('RA (deg)')
    ax2.set_ylabel('Dec (deg)')
    plt.savefig(plot_dir + 'HistsOfMostExcursiveFitToAnyRandomization_From' + str(rand_field_ids[0]) + '_To' + str(rand_field_ids[1]) + 'zCut_' + str(z_cuts[0]) + '_' + str(z_cuts[1]) + '.png')
    plt.show()

    sys.exit()


    sorted_fit_rand_vals, sorted_rand_field_ids = can.safeSortOneListByAnother(best_fit_rand_vals, [best_fit_rand_vals, rand_field_ids])
    print ('Here are the randomized field ids, in order of best (most improved) fit: ')
    print(sorted_rand_field_ids)
    best_fit_real_val = np.min(np.array(can.readInColumnsToList(real_file, file_dir = data_dir, n_ignore = 4, convert_to_float = 1, delimiter = ', ')[8]) / np.array(can.readInColumnsToList(real_file, file_dir = data_dir, n_ignore = 4, convert_to_float = 1, delimiter = ', ')[9]))
    n_better = len([val for val in best_fit_rand_vals if val > best_fit_real_val])
    n_trials = len(best_fit_rand_vals)
    prob_of_null_given_result = computeLikelihoodOfNullGivenTrials(n_trials, n_trials - n_better)
    print ('[n_trials, n_better] = ' + str([n_trials, n_better]))
    print ('prob_of_null_given_result  = ' + str(prob_of_null_given_result))
    f, ax = plt.subplots(1,1)
    n_hist_bins = 20
    hist = ax.hist(best_fit_rand_vals, bins = n_hist_bins, color = 'white', ec = 'k')
    hist_levels = hist[0]
    hist_centers= hist[1]
    hist_max = np.max(hist_levels)
    min_center = np.min(hist_centers)
    max_center = np.max(hist_centers)
    avg_center = (max_center + min_center) / 2
    t = ax.text(avg_center , hist_max / 4, "Better fit", ha="center", va="center", rotation=0, size=15,
    bbox=dict(boxstyle="larrow,pad=0.3", fc="cyan",  lw=2))
    ax.axvline(best_fit_real_val, c = 'r', linestyle = '--')
    ax.text(best_fit_real_val, hist_max / 2, 'Real improvement over null', rotation = 90, c = 'r', horizontalalignment = 'right', verticalalignment = 'center')
    ax.text(max_center, hist_max * 9 / 10, 'Real data < ' + str(n_better) + '/' + str(len(best_fit_rand_vals)) + ' of bootstrapped data, '
                                            + '\n' + 'meaning odds of this result in null case is ' + str(can.round_to_n(prob_of_null_given_result * 100, 3) ) + "%", c = 'k', horizontalalignment = 'right', verticalalignment = 'center')
    ax.set_xlabel('Best improvement over null fit')
    ax.set_ylabel(r'$N$ permutation tests')
    ax.set_title('Permutation test of SNe correlations')
    plt.savefig('/Users/sashabrownsberger/Documents/Harvard/physics/stubbs/SNIsotropyProject/plots/' + 'HistOfNullImprovements_GridDensity' + str(grid_density) + '_MinSN' + str(min_sn) + '_ComovingBin' + str(comoving_bin) + '.pdf')
    plt.show()
