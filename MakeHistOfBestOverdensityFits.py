import cantrips as can
import numpy as np
import matplotlib.pyplot as plt
import scipy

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
    data_dir = '/Users/sashabrownsberger/Documents/Harvard/physics/stubbs/SNIsotropyProject/SNeFieldFits/'
    min_sn = 14
    grid_density = 10
    comoving_bin = 100

    rand_field_ids = [i  for i in range(1, 42)] + [i  for i in range(43, 51)]
    rand_field_ids = [i  for i in range(1, 201)]
    rand_files = ['OverdensityFit' + str(i) + '_MinNSN_' + str(min_sn) + '_GridDens_' + str(grid_density) + '_BinSize_' + str(comoving_bin) + '_Rand1_fits.txt'  for i in rand_field_ids]
    real_file = 'OverdensityFit' + str(1) + '_MinNSN_' + str(min_sn) + '_GridDens_' + str(grid_density) + '_BinSize_' + str(comoving_bin) + '_Rand0_fits.txt'

    best_fit_rand_vals = [np.min(np.array(can.readInColumnsToList(rand_file, file_dir = data_dir, n_ignore = 4, convert_to_float = 1, delimiter = ', ', verbose = 0)[8]) / np.array(can.readInColumnsToList(rand_file, file_dir = data_dir, n_ignore = 4, convert_to_float = 1, delimiter = ', ')[9])) for rand_file in rand_files]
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
