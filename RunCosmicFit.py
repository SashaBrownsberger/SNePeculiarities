import sys
import numpy as np
import CosmicFitterClass as cfc

if __name__ == '__main__':
    dir_base = '/Users/sashabrownsberger/Documents/Projects/SNePeculiarities/'
    print ('Here 1')
    fitter = cfc.CosmicFitter(
        dir_base            = dir_base,
        root_dir            = '',
        plot_dir            = 'plots/',
        fit_res_dir         = 'mcmcResults/',
        sn_data_type        = 'pantheon_plus',
        covariance_file     = 'OriginalSNDataFiles/covmat_NOSYS.txt',
        params_to_overplot  = None,
    )
    print ('Here 2')
    params_to_vary = ['OmM', 'H0', 'w0']
    init_guess     = np.array([0.3, 70.0, -1])
    print ('[init_guess, params_to_vary] = ' + str([init_guess, params_to_vary] ))
    fitter.doFullCosmicFit(
        init_guess       = init_guess,
        params_to_vary   = params_to_vary,
        n_mcmc_steps     = 2000,
        n_mcmc_chains    = 32,
        save_mcmc        = 1,
        show_mcmc        = 0,
        additional_save_prefix = '',
        verbose          = 0,
    )
