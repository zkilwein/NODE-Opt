"""
Semi-batch reactor model reworked to match CS1 structure.
This follows the pattern from CS1_Sample_NN_Tests.ipynb with:
1. Clear separation of model generation
2. Support for neural ODE integration via OMLT
3. Modular structure for easy comparison between physical and neural models
"""
from pyomo.environ import *
from pyomo.dae import *
import numpy as np
import sys
import os

# Add current directory to path for imports
sys.path.insert(0, os.path.dirname(__file__))

num_collocation_points = 2  # Control collocation points per finite element.


def generate_semibatch_physical_model(tstepfail=0):
    """
    Generate the physical semibatch reactor model.
    This is the baseline model using physical equations only.

    Args:
        tstepfail: Cooling failure time step (0 = no failure)

    Returns:
        Pyomo ConcreteModel
    """

    m = ConcreteModel()

    # ========================================================================
    # PARAMETERS
    # ========================================================================
    # Reaction parameters
    m.k1 = Param(initialize=15.01)  # 1/s
    m.k2 = Param(initialize=85.01)  # 1/s
    m.E1 = Param(initialize=30000.0)  # kJ/kmol
    m.E2 = Param(initialize=40000.0)  # kJ/kmol
    m.R = Param(initialize=8.314)  # kJ/kmol/K

    # Physical properties
    m.Mwa = Param(initialize=50.0)  # kg/kmol
    m.rhor = Param(initialize=1000.0)  # kg/m^3
    m.cpr = Param(initialize=3.9)  # kJ/kg/K
    m.Tf = Param(initialize=300)  # K
    m.deltaH1 = Param(initialize=-40000.0)  # kJ/kmol
    m.deltaH2 = Param(initialize=-50000.0)  # kJ/kmol

    # Heat transfer parameters
    m.alphaj = Param(initialize=0.8)  # kJ/s/m^2/K
    m.alphac = Param(initialize=0.7)  # kJ/s/m^2/K
    m.Aj = Param(initialize=5.0)  # m^2
    m.Ac = Param(initialize=3.0)  # m^2

    # Equipment dimensions
    m.Vj = Param(initialize=0.9)  # m^3
    m.Vc = Param(initialize=0.07)  # m^3
    m.rhow = Param(initialize=700.0)  # kg/m^3
    m.cpw = Param(initialize=3.1)  # kJ/kg/K

    # Initial conditions
    m.Ca0 = Param(initialize=0.0)  # kmol/m^3
    m.Cb0 = Param(initialize=0.0)  # kmol/m^3
    m.Cc0 = Param(initialize=0.0)  # kmol/m^3
    m.Tr0 = Param(initialize=300.0)  # K
    m.Vr0 = Param(initialize=1.0)  # m^3

    # Cooling jacket failure parameters
    m.all_fail_times = Set(initialize=[2160*i for i in range(0, 11)])
    m.alphaj_fail = Param(initialize=0.3)  # kJ/s/m^2/K
    m.time_fail = Param(initialize=2160.0*tstepfail)  # s

    # ========================================================================
    # TIME DOMAIN
    # ========================================================================
    initial_times = [2160.0 * i for i in range(1, 21) if 2160 * i < 21600 + value(m.time_fail)]
    m.time = ContinuousSet(bounds=(0, 21600 + m.time_fail), initialize=initial_times)

    # ========================================================================
    # VARIABLES
    # ========================================================================
    # State variables
    m.Ca = Var(m.time, initialize=m.Ca0, bounds=(0, 15))
    m.Cb = Var(m.time, initialize=m.Cb0, bounds=(0, 15))
    m.Cc = Var(m.time, initialize=m.Cc0, bounds=(0, 15))
    m.Vr = Var(m.time, initialize=m.Vr0)
    m.Tr = Var(m.time, initialize=m.Tr0)
    m.Tad = Var(m.time, initialize=300.0, bounds=(288, 453))
    m.Tc = Var(m.time, initialize=310.0, bounds=(288, 432))  # Control input
    m.Tj = Var(m.time, initialize=310.0, bounds=(288, None))
    m.Fa = Var(m.time, initialize=0.0, bounds=(0, 0.05))  # Control input
    m.cumFa = Var(m.time, initialize=0)

    # Derivatives
    m.dCa = DerivativeVar(m.Ca)
    m.dCb = DerivativeVar(m.Cb)
    m.dCc = DerivativeVar(m.Cc)
    m.dVr = DerivativeVar(m.Vr)
    m.dTr = DerivativeVar(m.Tr)
    m.dTj = DerivativeVar(m.Tj)
    m.dcumFa = DerivativeVar(m.cumFa)

    # Variables for nonanticipativity constraints (for PySP)
    m.Tc_nonant = Var(m.all_fail_times, initialize=310.0, bounds=(288, 432))
    m.Fa_nonant = Var(m.all_fail_times, initialize=0.0, bounds=(0, 0.05))

    # ========================================================================
    # DYNAMICS - PHYSICAL EQUATIONS
    # ========================================================================

    def _dCacon(m, t):
        return m.dCa[t] == m.Fa[t]/m.Vr[t] - m.k1*exp(-m.E1/(m.R*m.Tr[t]))*m.Ca[t]
    m.dCacon = Constraint(m.time, rule=_dCacon)

    def _dCbcon(m, t):
        return m.dCb[t] == m.k1*exp(-m.E1/(m.R*m.Tr[t]))*m.Ca[t] - \
                           m.k2*exp(-m.E2/(m.R*m.Tr[t]))*m.Cb[t]
    m.dCbcon = Constraint(m.time, rule=_dCbcon)

    def _dCccon(m, t):
        return m.dCc[t] == m.k2*exp(-m.E2/(m.R*m.Tr[t]))*m.Cb[t]
    m.dCccon = Constraint(m.time, rule=_dCccon)

    def _dVrcon(m, t):
        return m.dVr[t] == m.Fa[t]*m.Mwa/m.rhor
    m.dVrcon = Constraint(m.time, rule=_dVrcon)

    def _dTrcon(m, t):
        return m.rhor*m.cpr*m.dTr[t] == \
               m.Fa[t]*m.Mwa*m.cpr/m.Vr[t]*(m.Tf-m.Tr[t]) - \
               m.k1*exp(-m.E1/(m.R*m.Tr[t]))*m.Ca[t]*m.deltaH1 - \
               m.k2*exp(-m.E2/(m.R*m.Tr[t]))*m.Cb[t]*m.deltaH2 + \
               m.alphaj*m.Aj/m.Vr0*(m.Tj[t]-m.Tr[t]) + \
               m.alphac*m.Ac/m.Vr0*(m.Tc[t]-m.Tr[t])
    m.dTrcon = Constraint(m.time, rule=_dTrcon)

    def _singlecooling(m, t):
        if value(m.time_fail) == 0 or t <= value(m.time_fail):
            return m.Tc[t] == m.Tj[t]
        else:
            return Constraint.Skip
    m.singlecooling = Constraint(m.time, rule=_singlecooling)

    def _adTempcon(m, t):
        return (m.Tad[t]-m.Tr[t])*(m.rhor*m.cpr*m.Vr[t] +
        m.rhow*m.cpw*(m.Vj+m.Vc)) == \
        m.Vr[t]*((-m.deltaH1-m.deltaH2)*m.Ca[t] + (-m.deltaH2)*m.Cb[t])
    m.adTempcon = Constraint(m.time, rule=_adTempcon)

    def _dTjcon(m, t):
        if value(m.time_fail) == 0 or t <= value(m.time_fail):
            return Constraint.Skip
        else:
            return m.rhow*m.cpw*m.Vj*m.dTj[t] == \
        m.alphaj_fail*m.Aj*m.Vr[t]/m.Vr0*(m.Tj[t]-m.Tr[t])
    m.dTjcon = Constraint(m.time, rule=_dTjcon)

    def _dcumFacon(m, t):
        if t == m.time.first():
            return Constraint.Skip
        return m.dcumFa[t] == m.Fa[t]
    m.dcumFacon = Constraint(m.time, rule=_dcumFacon)

    # ========================================================================
    # CONSTRAINTS
    # ========================================================================
    m.cumFalimit = Constraint(expr=m.cumFa[m.time.last()] == 20)
    m.Cafinal = Constraint(expr=m.Ca[m.time.last()] <= 0.5)

    # ========================================================================
    # INITIAL CONDITIONS
    # ========================================================================
    def _initcon(m):
        yield m.Ca[m.time.first()] == m.Ca0
        yield m.Cb[m.time.first()] == m.Cb0
        yield m.Cc[m.time.first()] == m.Cc0
        yield m.Vr[m.time.first()] == m.Vr0
        yield m.Tr[m.time.first()] == m.Tr0
        yield m.cumFa[m.time.first()] == 0
    m.initcon = ConstraintList(rule=_initcon)

    # ========================================================================
    # NONANTICIPATIVITY CONSTRAINTS (for PySP)
    # ========================================================================
    def _Tc_nonantcon(m, t):
        if value(m.time_fail) == 0 or t <= value(m.time_fail):
            return m.Tc_nonant[t] == m.Tc[t]
        return Constraint.Skip
    m.Tc_nonantcon = Constraint(m.all_fail_times, rule=_Tc_nonantcon)

    def _Fa_nonantcon(m, t):
        if value(m.time_fail) == 0 or t <= value(m.time_fail):
            return m.Fa_nonant[t] == m.Fa[t]
        return Constraint.Skip
    m.Fa_nonantcon = Constraint(m.all_fail_times, rule=_Fa_nonantcon)

    # ========================================================================
    # OBJECTIVE
    # ========================================================================
    def ComputeFirstStageCost_rule(model):
        return 0
    m.FirstStageCost = Expression(rule=ComputeFirstStageCost_rule)

    def ComputeSecondStageCost_rule(model):
        return -m.Cb[m.time.last()]
    m.SecondStageCost = Expression(rule=ComputeSecondStageCost_rule)

    def total_cost_rule(model):
        return model.FirstStageCost + model.SecondStageCost
    m.Total_Cost_Objective = Objective(rule=total_cost_rule, sense=minimize)

    # ========================================================================
    # DISCRETIZATION
    # ========================================================================
    numfe = m.time.last()/2160.0
    disc = TransformationFactory('dae.collocation')
    disc.apply_to(m, nfe=numfe, ncp=4)
    disc.reduce_collocation_points(m, var=m.Fa, ncp=num_collocation_points, contset=m.time)
    disc.reduce_collocation_points(m, var=m.Tc, ncp=num_collocation_points, contset=m.time)

    return m


def generate_semibatch_neural_model(tstepfail=0, neural_model=None, y_scaling=None):
    """
    Generate semibatch model with neural ODE for temperature dynamics.
    This follows the CS1 pattern of integrating neural networks.

    Args:
        tstepfail: Cooling failure time step (0 = no failure)
        neural_model: Trained neural network model (Keras or similar)
        y_scaling: (y_mean, y_std) from training; required for normalized models

    Returns:
        Pyomo ConcreteModel with neural ODE integration
    """

    if neural_model is None:
        raise ValueError("Provide a trained neural_model for the reactor temperature equation")

    from omlt import OmltBlock, OffsetScaling
    from omlt.neuralnet import FullSpaceNNFormulation
    from omlt.io.keras import load_keras_sequential
    from tensorflow import keras

    m = ConcreteModel()

    # ========================================================================
    # PARAMETERS (same as physical model)
    # ========================================================================
    m.k1 = Param(initialize=15.01)
    m.k2 = Param(initialize=85.01)
    m.E1 = Param(initialize=30000.0)
    m.E2 = Param(initialize=40000.0)
    m.R = Param(initialize=8.314)
    m.Mwa = Param(initialize=50.0)
    m.rhor = Param(initialize=1000.0)
    m.cpr = Param(initialize=3.9)
    m.deltaH1 = Param(initialize=-40000.0)
    m.deltaH2 = Param(initialize=-50000.0)
    m.alphaj = Param(initialize=0.8)
    m.alphac = Param(initialize=0.7)
    m.Aj = Param(initialize=5.0)
    m.Ac = Param(initialize=3.0)
    m.Vj = Param(initialize=0.9)
    m.Vc = Param(initialize=0.07)
    m.rhow = Param(initialize=700.0)
    m.cpw = Param(initialize=3.1)
    m.Ca0 = Param(initialize=0.0)
    m.Cb0 = Param(initialize=0.0)
    m.Cc0 = Param(initialize=0.0)
    m.Tr0 = Param(initialize=300.0)
    m.Vr0 = Param(initialize=1.0)
    m.all_fail_times = Set(initialize=[2160*i for i in range(0, 11)])
    m.alphaj_fail = Param(initialize=0.3)
    m.time_fail = Param(initialize=2160.0*tstepfail)

    # ========================================================================
    # TIME DOMAIN
    # ========================================================================
    initial_times = [2160.0 * i for i in range(1, 21) if 2160 * i < 21600 + value(m.time_fail)]
    m.time = ContinuousSet(bounds=(0, 21600 + m.time_fail), initialize=initial_times)

    # ========================================================================
    # VARIABLES
    # ========================================================================
    m.Ca = Var(m.time, initialize=m.Ca0, bounds=(0, 15))
    m.Cb = Var(m.time, initialize=m.Cb0, bounds=(0, 15))
    m.Cc = Var(m.time, initialize=m.Cc0, bounds=(0, 15))
    m.Vr = Var(m.time, initialize=m.Vr0)
    m.Tr = Var(m.time, initialize=m.Tr0)
    m.Tad = Var(m.time, initialize=300.0, bounds=(288, 453))
    m.Tc = Var(m.time, initialize=310.0, bounds=(288, 432))
    m.Tj = Var(m.time, initialize=310.0, bounds=(288, None))
    m.Fa = Var(m.time, initialize=0.0, bounds=(0, 0.05))
    m.cumFa = Var(m.time, initialize=0)

    m.dCa = DerivativeVar(m.Ca)
    m.dCb = DerivativeVar(m.Cb)
    m.dCc = DerivativeVar(m.Cc)
    m.dVr = DerivativeVar(m.Vr)
    m.dTr = DerivativeVar(m.Tr)
    m.dTj = DerivativeVar(m.Tj)
    m.dcumFa = DerivativeVar(m.cumFa)

    m.Tc_nonant = Var(m.all_fail_times, initialize=310.0, bounds=(288, 432))
    m.Fa_nonant = Var(m.all_fail_times, initialize=0.0, bounds=(0, 0.05))

    # ========================================================================
    # DYNAMICS - PHYSICAL EQUATIONS FOR NON-TEMPERATURE STATES
    # ========================================================================

    def _dCacon(m, t):
        return m.dCa[t] == m.Fa[t]/m.Vr[t] - m.k1*exp(-m.E1/(m.R*m.Tr[t]))*m.Ca[t]
    m.dCacon = Constraint(m.time, rule=_dCacon)

    def _dCbcon(m, t):
        return m.dCb[t] == m.k1*exp(-m.E1/(m.R*m.Tr[t]))*m.Ca[t] - \
                           m.k2*exp(-m.E2/(m.R*m.Tr[t]))*m.Cb[t]
    m.dCbcon = Constraint(m.time, rule=_dCbcon)

    def _dCccon(m, t):
        return m.dCc[t] == m.k2*exp(-m.E2/(m.R*m.Tr[t]))*m.Cb[t]
    m.dCccon = Constraint(m.time, rule=_dCccon)

    def _dVrcon(m, t):
        return m.dVr[t] == m.Fa[t]*m.Mwa/m.rhor
    m.dVrcon = Constraint(m.time, rule=_dVrcon)

    def _dcumFacon(m, t):
        if t == m.time.first():
            return Constraint.Skip
        return m.dcumFa[t] == m.Fa[t]
    m.dcumFacon = Constraint(m.time, rule=_dcumFacon)

    # ========================================================================
    # DYNAMICS - NEURAL REACTOR TEMPERATURE EQUATION
    # ========================================================================

    # Discretize first (before adding neural network constraints)
    numfe = m.time.last()/2160.0
    disc = TransformationFactory('dae.collocation')
    disc.apply_to(m, nfe=numfe, ncp=4)
    disc.reduce_collocation_points(m, var=m.Fa, ncp=num_collocation_points, contset=m.time)
    disc.reduce_collocation_points(m, var=m.Tc, ncp=num_collocation_points, contset=m.time)

    # Represent Keras input normalization with OMLT's OffsetScaling.
    if neural_model.input_shape[-1] != 7:
        raise ValueError("Expected seven inputs: Ca, Cb, Vr, Tr, Tj, Tc, Fa")
    layers = [layer for layer in neural_model.layers
              if not isinstance(layer, keras.layers.InputLayer)]
    if not layers or not isinstance(layers[0], keras.layers.Normalization):
        raise ValueError("Expected the input Normalization layer from train_semi.py")
    normalizer = layers[0]
    x_mean = np.asarray(normalizer.mean).reshape(-1)
    x_std = np.maximum(np.sqrt(np.asarray(normalizer.variance).reshape(-1)),
                       keras.backend.epsilon())
    if y_scaling is None:
        if hasattr(neural_model, 'y_mean') and hasattr(neural_model, 'y_std'):
            y_scaling = (neural_model.y_mean, neural_model.y_std)
        else:
            raise ValueError("Provide y_scaling=(y_mean, y_std) from semibatch_scaling.npz")
    y_mean, y_std = map(float, y_scaling)
    if not np.isfinite(y_mean) or not np.isfinite(y_std) or y_std <= 0:
        raise ValueError("Invalid target scaling parameters")

    dense_model = keras.Sequential([keras.layers.Input(shape=(7,))])
    for layer in layers[1:]:
        if not isinstance(layer, keras.layers.Dense):
            raise ValueError(f"Unsupported neural network layer: {layer.name}")
        dense_model.add(keras.layers.Dense.from_config(layer.get_config()))
        dense_model.layers[-1].set_weights(layer.get_weights())

    scaling = OffsetScaling(
        offset_inputs=dict(enumerate(map(float, x_mean))),
        factor_inputs=dict(enumerate(map(float, x_std))),
        offset_outputs={0: y_mean},
        factor_outputs={0: y_std},
    )
    net = load_keras_sequential(dense_model, scaling_object=scaling)
    formulation = FullSpaceNNFormulation(net)
    # Create OMLT block for each time point
    m.nn = OmltBlock(m.time)
    for t in m.time:
        m.nn[t].build_formulation(formulation)


    # OMLT external inputs and outputs are in physical units.
    # Input order: [Ca, Cb, Vr, Tr, Tj, Tc, Fa]
    def _nn_in1_rule(m, t):
        return m.Ca[t] == m.nn[t].inputs[0]
    m.nn_in1 = Constraint(m.time, rule=_nn_in1_rule)

    def _nn_in2_rule(m, t):
        return m.Cb[t] == m.nn[t].inputs[1]
    m.nn_in2 = Constraint(m.time, rule=_nn_in2_rule)

    def _nn_in3_rule(m, t):
        return m.Vr[t] == m.nn[t].inputs[2]
    m.nn_in3 = Constraint(m.time, rule=_nn_in3_rule)

    def _nn_in4_rule(m, t):
        return m.Tr[t] == m.nn[t].inputs[3]
    m.nn_in4 = Constraint(m.time, rule=_nn_in4_rule)

    def _nn_in5_rule(m, t):
        return m.Tj[t] == m.nn[t].inputs[4]
    m.nn_in5 = Constraint(m.time, rule=_nn_in5_rule)

    def _nn_in6_rule(m, t):
        return m.Tc[t] == m.nn[t].inputs[5]
    m.nn_in6 = Constraint(m.time, rule=_nn_in6_rule)

    def _nn_in7_rule(m, t):
        return m.Fa[t] == m.nn[t].inputs[6]
    m.nn_in7 = Constraint(m.time, rule=_nn_in7_rule)

    def _nn_out_rule(m, t):
        if t == m.time.first():
            return Constraint.Skip
        return m.dTr[t] == m.nn[t].outputs[0]
    m.nn_out = Constraint(m.time, rule=_nn_out_rule)

    # ========================================================================
    # REMAINING CONSTRAINTS (same as physical model)
    # ========================================================================

    def _singlecooling(m, t):
        if value(m.time_fail) == 0 or t <= value(m.time_fail):
            return m.Tc[t] == m.Tj[t]
        else:
            return Constraint.Skip
    m.singlecooling = Constraint(m.time, rule=_singlecooling)

    def _adTempcon(m, t):
        return (m.Tad[t]-m.Tr[t])*(m.rhor*m.cpr*m.Vr[t] +
        m.rhow*m.cpw*(m.Vj+m.Vc)) == \
        m.Vr[t]*((-m.deltaH1-m.deltaH2)*m.Ca[t] + (-m.deltaH2)*m.Cb[t])
    m.adTempcon = Constraint(m.time, rule=_adTempcon)

    def _dTjcon(m, t):
        if value(m.time_fail) == 0 or t <= value(m.time_fail):
            return Constraint.Skip
        else:
            return m.rhow*m.cpw*m.Vj*m.dTj[t] == \
        m.alphaj_fail*m.Aj*m.Vr[t]/m.Vr0*(m.Tj[t]-m.Tr[t])
    m.dTjcon = Constraint(m.time, rule=_dTjcon)

    m.cumFalimit = Constraint(expr=m.cumFa[m.time.last()] == 20)
    m.Cafinal = Constraint(expr=m.Ca[m.time.last()] <= 0.5)

    def _initcon(m):
        yield m.Ca[m.time.first()] == m.Ca0
        yield m.Cb[m.time.first()] == m.Cb0
        yield m.Cc[m.time.first()] == m.Cc0
        yield m.Vr[m.time.first()] == m.Vr0
        yield m.Tr[m.time.first()] == m.Tr0
        yield m.cumFa[m.time.first()] == 0
    m.initcon = ConstraintList(rule=_initcon)

    def _Tc_nonantcon(m, t):
        if value(m.time_fail) == 0 or t <= value(m.time_fail):
            return m.Tc_nonant[t] == m.Tc[t]
        return Constraint.Skip
    m.Tc_nonantcon = Constraint(m.all_fail_times, rule=_Tc_nonantcon)

    def _Fa_nonantcon(m, t):
        if value(m.time_fail) == 0 or t <= value(m.time_fail):
            return m.Fa_nonant[t] == m.Fa[t]
        return Constraint.Skip
    m.Fa_nonantcon = Constraint(m.all_fail_times, rule=_Fa_nonantcon)

    def ComputeFirstStageCost_rule(model):
        return 0
    m.FirstStageCost = Expression(rule=ComputeFirstStageCost_rule)

    def ComputeSecondStageCost_rule(model):
        return -m.Cb[m.time.last()]
    m.SecondStageCost = Expression(rule=ComputeSecondStageCost_rule)

    def total_cost_rule(model):
        return model.FirstStageCost + model.SecondStageCost
    m.Total_Cost_Objective = Objective(rule=total_cost_rule, sense=minimize)

    return m


def run_comparison():
    """
    Run comparison between physical and neural models.
    This follows the CS1 pattern of comparing different approaches.
    """
    from pyomo.environ import SolverFactory
    import matplotlib.pyplot as plt

    print("=" * 70)
    print("Semi-batch Reactor Model Comparison (CS1-style)")
    print("=" * 70)

    # Run physical model
    print("\n1. Running physical model...")
    physical_model = generate_semibatch_physical_model(tstepfail=0)
    solver = SolverFactory('ipopt')
    results = solver.solve(physical_model, tee=False)

    if results.solver.status == 'ok':
        print("✓ Physical model solved successfully")
        phys_obj = value(physical_model.Total_Cost_Objective)
        print(f"  Objective: {phys_obj:.4f}")
    else:
        print("✗ Physical model failed to solve")
        return

    # Extract physical model results
    phys_time = [float(t)/3600.0 for t in physical_model.time]
    phys_Ca = [value(physical_model.Ca[t]) for t in physical_model.time]
    phys_Cb = [value(physical_model.Cb[t]) for t in physical_model.time]
    phys_Tr = [value(physical_model.Tr[t]) for t in physical_model.time]
    phys_Tc = [value(physical_model.Tc[t]) for t in physical_model.time]
    phys_Fa = [value(physical_model.Fa[t]) for t in physical_model.time]

    # Try neural model if available
    from tensorflow import keras as k
    #from tensorflow import keras.models.load_model

    model_path = 'semibatch_neural_ode.keras'
    scaling_path = 'semibatch_scaling.npz'
    if os.path.exists(model_path):
        print(f"\n2. Running neural model from {model_path}...")
        neural_model = k.models.load_model(model_path, compile=False)
        with np.load(scaling_path) as scaling_data:
            y_scaling = (float(scaling_data['y_mean']), float(scaling_data['y_std']))
        neural_pyomo = generate_semibatch_neural_model(
            tstepfail=0,
            neural_model=neural_model,
            y_scaling=y_scaling
        )
        results = solver.solve(neural_pyomo, tee=False)

        if results.solver.status == 'ok':
            print("✓ Neural model solved successfully")
            neural_obj = value(neural_pyomo.Total_Cost_Objective)
            print(f"  Objective: {neural_obj:.4f}")

            # Extract neural model results
            neural_time = [float(t)/3600.0 for t in neural_pyomo.time]
            neural_Ca = [value(neural_pyomo.Ca[t]) for t in neural_pyomo.time]
            neural_Cb = [value(neural_pyomo.Cb[t]) for t in neural_pyomo.time]
            neural_Tr = [value(neural_pyomo.Tr[t]) for t in neural_pyomo.time]
            neural_Tc = [value(neural_pyomo.Tc[t]) for t in neural_pyomo.time]
            neural_Fa = [value(neural_pyomo.Fa[t]) for t in neural_pyomo.time]

            # Plot comparison
            plt.figure(figsize=(14, 10))

            # Concentrations
            plt.subplot(2, 2, 1)
            plt.plot(phys_time, phys_Ca, 'b-', linewidth=2, label='Physical Ca')
            plt.plot(neural_time, neural_Ca, 'r--', linewidth=2, label='Neural Ca')
            plt.plot(phys_time, phys_Cb, 'b:', linewidth=2, label='Physical Cb')
            plt.plot(neural_time, neural_Cb, 'r:', linewidth=2, label='Neural Cb')
            plt.xlabel('Time (hours)')
            plt.ylabel('Concentration (kmol/m³)')
            plt.title('Concentration Profiles')
            plt.legend()
            plt.grid(True, alpha=0.3)

            # Temperature
            plt.subplot(2, 2, 2)
            plt.plot(phys_time, phys_Tr, 'b-', linewidth=2, label='Physical Tr')
            plt.plot(neural_time, neural_Tr, 'r--', linewidth=2, label='Neural Tr')
            plt.xlabel('Time (hours)')
            plt.ylabel('Temperature (K)')
            plt.title('Reactor Temperature')
            plt.legend()
            plt.grid(True, alpha=0.3)

            # Cooling control
            plt.subplot(2, 2, 3)
            plt.plot(phys_time, phys_Tc, 'b-', linewidth=2, label='Physical Tc')
            plt.plot(neural_time, neural_Tc, 'r--', linewidth=2, label='Neural Tc')
            plt.xlabel('Time (hours)')
            plt.ylabel('Coil Temperature (K)')
            plt.title('Cooling Coil Temperature')
            plt.legend()
            plt.grid(True, alpha=0.3)

            # Feed control
            plt.subplot(2, 2, 4)
            plt.plot(phys_time, [f*3600 for f in phys_Fa], 'b-', linewidth=2, label='Physical Fa')
            plt.plot(neural_time, [f*3600 for f in neural_Fa], 'r--', linewidth=2, label='Neural Fa')
            plt.xlabel('Time (hours)')
            plt.ylabel('Feed Rate (m³/h)')
            plt.title('Feed Flow Rate')
            plt.legend()
            plt.grid(True, alpha=0.3)

            plt.tight_layout()
            plot_name = os.path.splitext(os.path.basename(__file__))[0] + '.png'
            plt.savefig(plot_name, dpi=150)
            print(f"\n✓ Saved comparison plot to {plot_name}")

            # Print comparison
            print("\n" + "=" * 70)
            print("Comparison Results")
            print("=" * 70)
            print(f"Physical model objective: {phys_obj:.4f}")
            print(f"Neural model objective:  {neural_obj:.4f}")
            print(f"Difference: {abs(phys_obj - neural_obj):.4f}")
            print(f"Relative error: {abs(phys_obj - neural_obj) / abs(phys_obj) * 100:.2f}%")
        else:
            print("✗ Neural model failed to solve")
    else:
        print(f"\n2. Neural model file {model_path} not found. Skipping neural solve.")


if __name__ == "__main__":
    run_comparison()
