import cantrips as can
import numpy as np
import matplotlib.pyplot as plt
import makePlotOfPS1MDFieldsClass as mpfc
import sys
from DirectoryArchive import DirectoryArchive
import os

def ConsolidateSNeFieldFits(grid_density, fitter_ids = [1], data_dir = '/Users/sashabrownsberger/Documents/Harvard/physics/stubbs/SNIsotropyProject/SNeFieldFits/',
                            min_sn = 14, comoving_bin = 100, rand = 0, hemispheres = [0, 1], angle_divs = 30, include_final_fit = 0, sort_data = 0):


        sn_data_type = 'pantheon_plus' #'pantheon_plus' #real - for old Pantheon data
        zHD = 1 # Was 1 for old Pantheon data
        overdensity_param = 200 #Delta, the fraction of background mass density that the average halo mass density must be
        n_good_fits_to_show = 5
        resid_profile_funct = 'exp_void'
        gal_dens_weighting = 0.0
        z_range = [0.0, 0.8]
        #angle_slices = range(1, angle_divs + 1)
        delimiter = ', '
        n_ignore = 4
        n_mcmc_steps = 1500

        init_comoving_bin_guess = 200
        angular_scale_PS1MD = 3.3   #The angular scale of PS1 is 3.3 degree in diameter (see Abstract of: https://iopscience.iop.org/article/10.1088/0004-637X/745/1/42/pdf).  So that times root(2)
        angular_scale_to_bin = angular_scale_PS1MD * 2

        files_to_consolidate = [can.flattenListOfLists([['OverdensityFit_2DMin' + str(fitter_id) + '_MinNSN_' + str(min_sn) + '_GridDens_' + str(grid_density) + '_BinSize_' + str(comoving_bin) + '_Hemisphere_' + str(hemispheres[i]) + '_RArange_' + str(angle_slice) + 'of' + str(angle_divs) + '_Rand' + str(rand) + '_fits.txt' for angle_slice in range(1, angle_divs+1)] for i in range(len(hemispheres))]) for fitter_id in fitter_ids]
        print ('files_to_consolidate = ' + str(files_to_consolidate))
        #files_to_consolidate = [can.flattenListOfLists([['OverdensityFit' + str(fitter_id) + '_MinNSN_' + str(min_sn) + '_GridDens_' + str(grid_density) + '_BinSize_' + str(comoving_bin) + '_Hemisphere_' + str(hemispheres[i]) + '_RArange_' + str(angle_slice) + 'of' + str(angle_divs) + '_Rand' + str(rand) + '_fits.txt' for angle_slice in range(1, angle_divs+1)] for i in range(len(hemispheres))]) for fitter_id in fitter_ids]

        #files_to_consolidate = [can.flattenListOfLists([['OverdensityFit' + str(fitter_id) + '_MinNSN_' + str(min_sn) + '_GridDens_' + str(grid_density) + '_BinSize_' + str(comoving_bin) + '_Hemisphere_' + str(hemispheres[i]) + '_RArange_' + str(angle_slice) + 'of' + str(angle_divs) + '_Rand' + str(rand) + '_fits.txt' for angle_slice in range(1, 7)] for i in range(len(hemispheres))]) for fitter_id in fitter_ids]
        #print ('files_to_consolidate = ' + str(files_to_consolidate))
        for i in range(len(files_to_consolidate)):
            file_set = files_to_consolidate[i]
            for j in range(len(file_set)):
                file = file_set[j]
                if not(os.path.isfile(data_dir + file)):
                    print ('Could not find file ' + data_dir + file)
        files_to_consolidate = [ [file for file in file_set if os.path.isfile(data_dir + file) ] for file_set in files_to_consolidate]
        #print ('files_to_consolidate = ' + str(files_to_consolidate))
        file_roots = ['OverdensityFit' + str(fitter_id) + '_MinNSN_' + str(min_sn) + '_GridDens_' + str(grid_density) + '_BinSize_' + str(comoving_bin) +  '_Rand' + str(rand) + '_fits'  for fitter_id in fitter_ids]
        files_to_save = [root + ('' if sort_data else '_unsorted') + '.txt' for root in file_roots]


        best_rows = []

        for i in range(len(files_to_consolidate)):
            field_plotter = mpfc.PanStarsFieldManager(1, full_sdss_gal_data_file = 'SDSS_fullCoverage_SDSSGals_pzAll.csv', preloaded_sdss_gals = None, gal_dens_weighting = gal_dens_weighting, z_range = z_range, sn_data_type = sn_data_type, zHD = zHD, cutoff_radius_Mpc = init_comoving_bin_guess, NFW_overdensity_param = overdensity_param, resid_from_grav = 0, resid_from_vel = 1, resid_profile_funct = resid_profile_funct, randomize_all_sn = rand, n_mcmc_steps = n_mcmc_steps, hemisphere = hemispheres[0], angle_divs = angle_divs, angle_slice = 0, angular_scale_to_bin = angular_scale_to_bin )
            header = (can.readInRowsToList(files_to_consolidate[i][0], file_dir = data_dir, delimiter = delimiter) [0:n_ignore])
            #print ('header = ' + str(header))
            header = [delimiter.join(header_elem) for header_elem in header]
            #print ('header = ' + str(header))
            read_in_data = [can.readInRowsToList(file, file_dir = data_dir, delimiter = delimiter, n_ignore = n_ignore, n_ignore_end = (0 if include_final_fit else 1), convert_to_float = 1, verbose = 0) for file in files_to_consolidate[i]]
            data_to_save = can.flattenListOfLists(read_in_data)
            cols = np.transpose(data_to_save).tolist()
            if sort_data:
                print ('Sorting data by goodness of fit...')
                r_chi_sqr_ratio_col = np.array(cols[8]) / np.array(cols[9])
                #print ('r_chi_sqr_ratio_col = ' + str(r_chi_sqr_ratio_col))
                prob_improvement_col = cols[-1]
                sorted_cols = can.safeSortOneListByAnother(r_chi_sqr_ratio_col, cols)
            else:
                sorted_cols = cols
            #sorted_cols = [can.niceReverse(col) for col in sorted_cols]
            data_to_save = np.transpose(sorted_cols).tolist()
            with open(data_dir + files_to_save[i], 'w') as f:
                print ('Writing consolidated data to ' + str(files_to_save[i]))
                for header_line in header:
                    f.write(header_line + '\n')
                for row in data_to_save:
                    f.write(delimiter.join([str(elem) for elem in row]) + '\n')
            #best_row = data_to_save[np.argmin([float(row[-3]) / float(row[-2]) for row in data_to_save])]
            best_row = data_to_save[0]
            print ('best_row = ' + str(best_row))
            best_rows = best_rows + [best_row]
            spherical_points = [ [float(row[k]) for k in range(0, 3) ] for row in data_to_save]
            fit_params =  [ [float(row[k]) for k in range(3, 8) ] for row in data_to_save ]
            #fit_params = [ spherical_points[j] + [float(data_to_save[j][k]) for k in range(3, 5) ] for j in range(len(data_to_save)) ]
            #fit_params =  [ [float(row[k]) for k in range(3, 5) ] for row in data_to_save ]

            fit_results = [ [float(row[k]) for k in range(8, 14) ] for row in data_to_save]
            #fit_results = [ [float(row[k]) for k in range(5, 8) ] for row in data_to_save]
            fits = [[fit_params[k]] + fit_results[k] for k in range(len(data_to_save))]
            #print ('spherical_points = ' + str(spherical_points))
            #print ('fit_params = ' + str(fit_params))
            #print ('fit_results = ' + str(fit_results))
            print ('Plotting fit results...')
            field_plotter.makePlotOfOneDFits(spherical_points, fits, save_plot_prefix = file_roots[i], fig_size_unit = 2.5, comoving_bin = comoving_bin, n_fits_x = 1, n_fits_y = 1, figsize = [14, 12], legend_fontsize = 11, ticksize = 12, labelsize = 14, n_legend_cols = 9)

        return best_rows



if __name__ == "__main__":
    """
    Example from command line:
rand=0
comoving_bin=100
fitter_ids=[1]
grid_densities=[10]
hemispheres_sets=[[both],[both]]
angle_divs_set=[720]
python ConsolidateSNeFieldFits.py $rand $comoving_bin $fitter_ids $grid_densities $hemispheres_sets $angle_divs_set

OR

rand=1
comoving_bin=100
fitter_ids=[1,2,3,4,5,6,7,8,9,10]
grid_densities=[10]
hemispheres_sets=[[both]]
angle_divs_set=[720]
python ConsolidateSNeFieldFits.py $rand $comoving_bin $fitter_ids $grid_densities $hemispheres_sets $angle_divs_set

    """
    args = sys.argv[1:]
    rand, comoving_bin, fitter_ids, grid_densities, hemispheres_sets, angle_divs_set = args
    rand = int(rand)
    comoving_bin = int(comoving_bin)
    fitter_ids = [int(elem) for elem in can.recursiveStrToListOfLists(fitter_ids) ]
    grid_densities = [int(elem) for elem in can.recursiveStrToListOfLists(grid_densities) ]
    hemispheres_sets = can.recursiveStrToListOfLists(hemispheres_sets)
    angle_divs_set = [int(elem) for elem in can.recursiveStrToListOfLists(angle_divs_set) ]
    #print ('rand = ' + str(rand))
    #print('comoving_bin = ' + str(comoving_bin))
    #print ('fitter_ids = ' + str(fitter_ids))
    #print ('grid_densities = ' + str(grid_densities))
    #print ('hemispheres_sets = ' + str(hemispheres_sets))
    #print ('angle_divs_set = ' + str(angle_divs_set))
    """
    comoving_bin = 100
    rand = 1
    if comoving_bin == 100:
        if rand:
            fitter_ids = list(range(42, 43))
            grid_densities = [24]
            hemispheres_sets = [ ['both']]
            angle_divs_set = [60 ]
        else:
            grid_densities =  [ 19,       20,    21,      22,       23,       24,        25,       26,       27,       28,       29,        30,     35,      40,     45,      50,     55,       60 ]
            hemispheres_sets = [['both'],[0,1], ['both'], ['both'], ['both'], ['both'], ['both'], ['both'], ['both'], ['both'], ['both'],  [0,1], ['both'], [0,1], ['both'], [0,1], ['both'], ['both']]
            angle_divs_set = [ 30,       30,    30,      30,       30,       30,        30,       30,       30,       30,       30,        30,     30,      30,     30,      30,     30,       30 ]
            fitter_ids = [1]
    elif comoving_bin == 150:
        grid_densities =  [ 20,       22,       25,       27,        30,        30,       32,        35,         40,      50,       60 ]
        hemispheres_sets = [['both'], ['both'], ['both'], ['both'],  ['both'],  ['both'], ['both'], ['both'],  ['both'],  ['both'], ['both']]
        angle_divs_set =  [ 180,      180,       180,      180,       180,       60,       180,       180,        60,      60,       60]
        grid_densities = [23]
        hemispheres_sets = [['both']]
        angle_divs_set = [180 ]
        fitter_ids = [1]
    """

    dir_archive = DirectoryArchive()
    best_rows = []
    sort_data = 0
    #print ('grid_densities = ' + str(grid_densities))
    for i in range(len(grid_densities)):
        #print ('i = ' + str(i))
        grid_density = grid_densities[i]
        hemispheres = hemispheres_sets[i]
        angle_divs = angle_divs_set [i]
        print ('[grid_density, hemispheres, angle_divs] = ' + str([grid_density, hemispheres, angle_divs]))
        best_row = ConsolidateSNeFieldFits(grid_density, data_dir = dir_archive.getFieldFitsDir(),
                                min_sn = 14, comoving_bin = comoving_bin, rand = rand, hemispheres = hemispheres, angle_divs = angle_divs, fitter_ids = fitter_ids, include_final_fit = 0, sort_data = sort_data)[0]
        best_rows = best_rows + [best_row]
        #print ('!!!! ===>>> Ratio of real to null r Chi Sqr = ' + str(float(best_row[8]) / float(best_row[9])) + ' <<<=== !!!!')
        print ('best_row = ' + str(best_row))

    for i in range(len(grid_densities)):
        print ('For grid density: ' + str(grid_densities[i]))
        best_params = [best_row[6], best_row[7], best_row[3], best_row[4], best_row[5] ]
        #best_params = [best_row[3], best_row[4], best_row[5], best_row[1] , best_row[2] ]
        print ('delta_0, rs, zc, RA, Dec =  ' + ','.join([str(elem) for elem in best_params]))
        #print (float(best_rows[i][-3]) / float(best_rows[i][-2]))
        print ('!!!! ===>>> Ratio of real to null r Chi Sqr = ' + str(float(best_row[8]) / float(best_row[9])) + ' <<<=== !!!!')

    print ('Done.')
