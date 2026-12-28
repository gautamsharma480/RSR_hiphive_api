from ase.io import read
#from hiphive import *
from hiphive import ForceConstants
from hiphive import ClusterSpace, ForceConstantPotential, enforce_rotational_sum_rules
from hiphive.cutoffs import estimate_maximum_cutoff
from hiphive.utilities import extract_parameters

prim = read('POSCAR-unitcell')
supercell = read('SPOSCAR')

###Define a cluster space using the largest cutoff you can
max_cutoff = estimate_maximum_cutoff(supercell)-0.01
cutoffs = [7] #[max_cutoff] # only second order needed
cs = ClusterSpace(prim, cutoffs)

#import the phonopy force constants using the correct supercell also provided by phonopy
fcs = ForceConstants.read_phonopy(supercell, 'FORCE_CONSTANTS_FULL',format='text')

###Find the parameters that best fits the force constants given you cluster space
parameters = extract_parameters(fcs, cs)

# ['Huang' ,'Born-Huang']
###Enforce the rotational sum rules
parameters_rot = enforce_rotational_sum_rules(cs, parameters, ['Huang','Born-Huang'])
#parameters_trans = enforce_translational_sum_rules

###use the new parameters to make a fcp and then create the force constants and write to a phonopy file
fcp = ForceConstantPotential(cs, parameters_rot)
fcs = fcp.get_force_constants(supercell)
fcs.write_to_phonopy('FORCE_CONSTANTS_RSR', format='text')
