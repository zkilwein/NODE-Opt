"""PySP-style stochastic semibatch comparison (physical vs neural ODE).
Run alongside your working tanh version of semibatch_cs1_style.py.
"""
from pathlib import Path
from time import perf_counter
import numpy as np
import pyomo.environ as pyo
from pyomo.opt import check_optimal_termination
from semibatch_single_scenario import (
    generate_semibatch_physical_model,
    generate_semibatch_neural_model,
)

HERE = Path(__file__).resolve().parent
SCENARIOS = (0, 5,10)  # No failure and four evenly spaced failure steps.
SCENARIOS = (0,1,2,3,4, 5,6,7,8,9,10) 
FEATURES = ('Ca', 'Cb', 'Vr', 'Tr', 'Tj', 'Tc', 'Fa')


def build_extensive_form(scenarios=SCENARIOS, neural_model=None, y_scaling=None):
    m = pyo.ConcreteModel()
    scenarios = tuple(scenarios)
    if not scenarios or len(set(scenarios)) != len(scenarios) or any(s not in range(11) for s in scenarios):
        raise ValueError("Choose unique integer failure steps from 0 through 10.")
    m.S = pyo.Set(initialize=scenarios, ordered=True)
    m.probability = pyo.Param(m.S, initialize=1.0 / len(scenarios))
    m.scenario = pyo.Block(m.S)
    for s in m.S:
        if neural_model is None:
            sub = generate_semibatch_physical_model(tstepfail=s)
        else:
            sub = generate_semibatch_neural_model(
                tstepfail=s, neural_model=neural_model, y_scaling=y_scaling)
        sub.Total_Cost_Objective.deactivate()
        m.scenario[s].transfer_attributes_from(sub)

    # Reproduce PySP first-stage master variables and linking constraints.
    # Each scenario's existing helper constraints link actual controls
    # to these proxies only while the cooling jacket has not failed.
    m.shared_time = pyo.Set(initialize=[2160*i for i in range(11)])
    m.Fa_master = pyo.Var(m.shared_time, initialize=0.0, bounds=(0, 0.05))
    m.Tc_master = pyo.Var(m.shared_time, initialize=310.0, bounds=(288, 432))
    m.nonant_Fa = pyo.Constraint(m.S, m.shared_time, rule=lambda m,s,t:
        m.scenario[s].Fa_nonant[t] == m.Fa_master[t])
    m.nonant_Tc = pyo.Constraint(m.S, m.shared_time, rule=lambda m,s,t:
        m.scenario[s].Tc_nonant[t] == m.Tc_master[t])
    m.obj = pyo.Objective(expr=sum(m.probability[s] *
        (m.scenario[s].FirstStageCost + m.scenario[s].SecondStageCost)
        for s in m.S), sense=pyo.minimize)
    return m


def warm_start(target, source): #NOT BEING USED IN RUNS
    """Transfer reactor values from the physical EF, not NN internals."""
    for name in ("Fa_master", "Tc_master"):
        for t in target.shared_time:
            val = getattr(source, name)[t].value
            if val is not None:
                getattr(target, name)[t].set_value(val)
    for s in target.S:
        dst, src = target.scenario[s], source.scenario[s]
        for v in src.component_objects(pyo.Var, descend_into=False):
            other = dst.find_component(v.local_name)
            if other is None:
                continue
            for i in v:
                if i in other and v[i].value is not None:
                    other[i].set_value(v[i].value)


def solve(m, label):
    solver = pyo.SolverFactory('ipopt')
    solver.options['max_iter'] = 5000
    solver.options['tol'] = 1e-7
    start = perf_counter()
    result = solver.solve(m, tee=True, load_solutions=False)
    elapsed = perf_counter() - start
    print(f'{label}: {result.solver.termination_condition}, {elapsed:.2f} s')
    if not check_optimal_termination(result):
        raise RuntimeError(f'{label} did not converge; not comparing invalid results.')
    m.solutions.load_from(result)
    return elapsed


def compare(physical, neural, physical_time, neural_time):
    print('\n=== Stochastic comparison ===')
    print(f'Solve time (physical / neural): {physical_time:.3f} / {neural_time:.3f} s')
    for label, m in [('Physical', physical), ('Neural', neural)]:
        nv = sum(1 for _ in m.component_data_objects(pyo.Var))
        nc = sum(1 for _ in m.component_data_objects(pyo.Constraint, active=True))
        print(f'{label}: expected Cb={-pyo.value(m.obj):.8f}, variables={nv}, constraints={nc}')
    print('Scenario       Physical Cb       Neural Cb       Difference (NN - physical)')
    for s in physical.S:
        a,b = physical.scenario[s], neural.scenario[s]
        x,y = pyo.value(a.Cb[a.time.last()]), pyo.value(b.Cb[b.time.last()])
        print(f'{s:8} {x:17.8f} {y:15.8f} {y-x:20.8f}')
    x,y = -pyo.value(physical.obj), -pyo.value(neural.obj)
    print(f'Expected Cb difference: {y-x:+.8f}')
    if abs(x)>1e-12:
        print(f'Absolute relative difference: {100*abs(y-x)/abs(x):.4f}%')
    for label,m in [('Physical',physical),('Neural',neural)]:
        for name in ('Fa','Tc'):
            master = getattr(m, name + '_master')
            err = max(abs(pyo.value(getattr(m.scenario[s], name)[t]) - pyo.value(master[t]))
                      for s in m.S for t in m.shared_time
                      if s == 0 or t <= pyo.value(m.scenario[s].time_fail))
            print(f'{label} maximum pre-failure {name} mismatch: {err:.3e}')


def plot_comparison(physical, neural):
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    colors = plt.get_cmap('tab20').colors[::2] + ('black',)
    scenario_handles = [
        Line2D([], [], color=color, label='No failure' if s == 0 else f'Failure at {s*0.6:g} h')
        for s, color in zip(physical.S, colors)
    ]
    fields = [('Ca','Ca (kmol/m³)'),('Cb','Cb (kmol/m³)'),
              ('Tr','Tr (K)'),('Tj','Tj (K)'),('Tc','Tc (K)'),('Fa','Fa (kmol/s)')]
    for ax,(name, ylabel) in zip(axes.flat,fields):
        for j, s in enumerate(physical.S):
            for model,style in [(physical,'-'),(neural,'--')]:
                b=model.scenario[s]
                ax.plot([float(t)/3600 for t in b.time],
                        [pyo.value(getattr(b,name)[t]) for t in b.time],
                        linestyle=style,color=colors[j])
        for s in physical.S:
            if s != 0:
                ax.axvline(s*0.6,color='0.5',linestyle=':',linewidth=0.7)
        ax.set(xlabel='Time (h)',ylabel=ylabel)
        ax.grid(alpha=0.25)
    model_handles = [Line2D([], [], color='0.25', linestyle=style, label=label)
                     for label, style in [('Physical', '-'), ('Neural', '--')]]
    fig.legend(handles=model_handles + scenario_handles, loc='lower center', ncol=7, fontsize=8)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(HERE/'semibatch_stochastic_comparison.png',dpi=160)
    plt.show()


def main(scenarios=SCENARIOS, initialize_from_physical=False):
    from tensorflow import keras
    scenarios = tuple(scenarios)
    print(f'Scenario failure steps (0 means no failure): {scenarios}')
    physical = build_extensive_form(scenarios=scenarios)
    physical_time = solve(physical, 'Physical EF')
    net = keras.models.load_model(HERE/'semibatch_neural_ode.keras', compile=False)
    with np.load(HERE/'semibatch_scaling.npz') as data:
        scaling = (float(data['y_mean']), float(data['y_std']))
    neural = build_extensive_form(scenarios=scenarios, neural_model=net, y_scaling=scaling)
    if initialize_from_physical:
        print("Using physical solution as initial guess for neural network.")
        warm_start(neural, physical)
    neural_time = solve(neural, 'Neural EF')
    compare(physical, neural, physical_time, neural_time)
    plot_comparison(physical, neural)
    return physical, neural


if __name__ == '__main__':
    physical_ef, neural_ef = main()
