"""Export the added manuscript tables as CSV and compilable LaTeX fragments."""
from pathlib import Path
import csv,json,math
from plot_qnm_proximity import qnm_plot_data
ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/'codes/results/response_checks';OUT=ROOT/'tables'
LABELS={'bardeen':'Bardeen','hayward':'Hayward','fan_wang':'Fan--Wang'}
MANUSCRIPT_TABLES = (
    'Table_04_metric_prescriptions', 'Table_05_null_static_split',
    'Table_06_axial_metric_prescriptions', 'Table_07_qnm_proximity',
    'Table_08_dynamic_convergence', 'Table_09_quadratic_plateau',
    'Table_10_axial_quadratic_scaling', 'Table_11_polar_peak_convergence',
    'Table_12_axial_peak_convergence', 'Table_13_schwarzschild_response',
)


def read(name):return json.loads((DATA/name).read_text())
def tex_value(v):
    if isinstance(v,(int,float)):
        if v==0:return '$0$'
        if abs(v)<1e-3 or abs(v)>=1e4:
            a,e=f'{v:.8e}'.split('e');return '$'+a+r'\times10^{'+str(int(e))+'}$'
        return f'${v:.9f}$'
    return str(v).replace('_',r'\_')

def export(name,rows,caption,heads=None):
    keys=list(rows[0])
    with (OUT/f'{name}.csv').open('w',newline='',encoding='utf-8') as h:
        w=csv.DictWriter(h,fieldnames=keys);w.writeheader();w.writerows(rows)
    headings=heads or [k.replace('_',r'\_') for k in keys]
    lines=[r'\begin{table}[htbp]',r'\centering\small',r'\caption{'+caption+'}',r'\begin{tabular}{'+'l'*len(keys)+'}',r'\hline',' & '.join(headings)+r' \\',r'\hline']
    if len(keys)>=6:
        lines.insert(3,r'\resizebox{\textwidth}{!}{')
    lines+=[' & '.join(tex_value(r[k]) for k in keys)+r' \\' for r in rows]
    lines += [r'\hline',r'\end{tabular}']
    if len(keys)>=6:lines.append('}')
    lines.append(r'\end{table}')
    (OUT/f'{name}.tex').write_text('\n'.join(lines)+'\n')

def export_axial_prescriptions():
    with (OUT / 'Fan_Wang_axial_metric_prescriptions.csv').open(newline='') as stream:
        columns = (
            'omega_M', 'source_real', 'local_tail_real', 'gravitational_tail_real',
            'electromagnetic_tail_real', 'total_tail_real', 'delta_can_real', 'delta_full_real',
        )
        rows = [
            {column: float(row[column]) for column in columns}
            for row in csv.DictReader(stream)
            if row['outer_frequency_power'] == '6' and row['radii'] == '10 12 14 16'
        ]
    headings = [
        r'$M\omega$', '$S$', r'$D_{g{\rm s}}$', r'$c_gD_{g{\rm r}}$', r'$c_eD_{e{\rm r}}$',
        '$D$', r'$\Delta k_{2,-}^{\rm can}$', r'$\Delta k_{2,-}^{\rm full}$',
    ]
    export('Table_06_axial_metric_prescriptions', rows,
           r'Fan--Wang axial metric reconstruction at $\ell_{\rm FW}/\ell_{\rm ext}=0.9$.', headings)


def export_qnm_diagnostics():
    alignment = []
    for number, parity in ((11, 'polar'), (12, 'axial')):
        convergence = []
        for model, label in LABELS.items():
            broad, ringdown = qnm_plot_data(model, parity)
            for fit in ringdown:
                ratio = fit['ell_over_ell_ext']
                peak = fit['real_axis_peak_M']
                frequency = fit['ringdown_frequency_M']
                damping = fit.get('ringdown_damping_M', fit.get('ringdown_damping_rate_M'))
                detuning = abs(peak - frequency) / damping
                alignment.append(dict(
                    geometry=label, parity=parity, regularization_ratio=ratio,
                    peak_omega_M=peak, omega_R_M=frequency, damping_M=damping,
                    damping_width_offset=detuning, qnm_aligned='Yes' if detuning <= 1 else 'No',
                ))
                values = {
                    int(row['strict_controls']): complex(row['delta_Rgg_real'], row['delta_Rgg_imag'])
                    for row in broad
                    if math.isclose(row['ell_over_ell_ext'], ratio)
                    and math.isclose(row['omega_M'], peak)
                }
                relative_change = abs(values[1] - values[0]) / abs(values[1])
                convergence.append(dict(
                    geometry=label, regularization_ratio=ratio, peak_omega_M=peak,
                    relative_peak_response_change_percent=100 * relative_change,
                ))
        export(f'Table_{number}_{parity}_peak_convergence', convergence,
               f'Numerical convergence of the {parity} master-field response at each maximum.',
               ['Geometry', r'$\ell_X/\ell_{\rm ext}$', r'$M\omega_{\rm peak}$', 'Change (percent)'])
    export('Table_07_qnm_proximity', alignment, 'QNM proximity of the real-frequency maxima.',
           ['Geometry', 'Parity', r'$\ell_X/\ell_{\rm ext}$', r'$M\omega_{\rm peak}$',
            r'$M\omega_R$', r'$M|\omega_I|$', r'$\Delta_{\rm QNM}$', 'QNM aligned'])


def main():
    OUT.mkdir(exist_ok=True)
    export_axial_prescriptions()
    export_qnm_diagnostics()
    comp=read('prescription_comparison.json');rows=comp['rows'];z=rows[0]
    export('Table_04_metric_prescriptions',[dict(omega_M=r['omega_M'],source_real=r['source_coefficient_real'],local_tail_real=r['local_tail_real'],homogeneous_tail_real=r['response_g_tail_real'],total_tail_real=r['total_response_real'],canonical_k_real=r['canonical_k_real'],full_metric_k_real=r['full_metric_k_real']) for r in rows],r'Hayward polar metric reconstruction at $\ell_H/\ell_{\rm ext}=0.9$, $M=1$.', [r'$M\omega$','$S$',r'$D_{g{\rm s}}$',r'$c_gD_{g{\rm r}}$','$D$',r'$\Re\mathcal K^{\rm can}$',r'$\Re\mathcal K^{\rm full}$'])
    export('Table_05_null_static_split',[
        dict(quantity='Free homogeneous source coefficient',value=0.),
        dict(quantity='Canonical static branch amplitude',value=comp['cg0_real']),
        dict(quantity='Homogeneous metric contribution',value=z['response_g_tail_real']),
        dict(quantity='Local metric source tail',value=z['local_tail_real']),
        dict(quantity='Total static metric ratio',value=z['metric_ratio_real']),
        dict(quantity='Common static anchor',value=comp['k_static'])], 'Static branch separation for the Hayward polar example.')
    with (OUT/'matching_window_sensitivity.csv').open(newline='') as stream:
        window_shifts = {
            (r['model'], r['parity'], float(r['omega_M'])): float(r['relative_change_percent'])
            for r in csv.DictReader(stream)
        }
    convergence=[];plateau=[]
    for parity in ['polar','axial']:
        for model in LABELS:
            data=read(f'{model}_{parity}.json')['rows']
            for r in data:
                if r['omega_M'] in [.002,.004,.006]:
                    convergence.append(dict(geometry=LABELS[model],parity=parity,omega_M=r['omega_M'],delta_k_real=r['delta_real'],relative_residual_percent=100*r['window_max_residual']/abs(r['delta_real']),window_shift_percent=window_shifts[model,parity,r['omega_M']]))
            if parity=='polar':
                lookup={r['omega_M']:r for r in data}
                plateau.append(dict(geometry=LABELS[model],delta_k_over_Momega2_at_0p0005=lookup[.0005]['scaled_delta'],delta_k_over_Momega2_at_0p001=lookup[.001]['scaled_delta'],delta_k_over_Momega2_at_0p002=lookup[.002]['scaled_delta'],delta_k_over_Momega2_at_0p004=lookup[.004]['scaled_delta']))
    export('Table_08_dynamic_convergence',convergence,r'Canonical dynamical correction at $\ell/\ell_{\rm ext}=0.9$.', ['Geometry','Parity',r'$M\omega$',r'$\Delta k_2$','Residual (percent)','Window shift (percent)'])
    export('Table_09_quadratic_plateau',plateau,r'Polar $\Delta k_2/(M\omega)^2$ at $\ell/\ell_{\rm ext}=0.9$.',['Geometry',r'$0.0005$',r'$0.001$',r'$0.002$',r'$0.004$'])
    schw=read('schwarzschild_benchmark.json')
    export('Table_13_schwarzschild_response',[dict(omega_M=r['omega_M'],real_over_omega2=r['real_over_omega2'],imag_over_omega=r['imag_over_omega'],current_relative_error=r['flux_relative_error']) for r in schw['rows'] if r['omega_M']<=.002],r'Schwarzschild axial response in the canonical Regge--Wheeler normalization.',[r'$M\omega$',r'$\Re\Delta b/(M\omega)^2$',r'$\Im b/(M\omega)$','Current error'])
    regular=[dict(regularization_ratio=r['ratio'],real_over_omega2=r['real_over_omega2'],imag_over_omega=r['imag_over_omega']) for r in schw['regularization_limit']]
    zero=next(r for r in schw['rows'] if r['omega_M']==.001)
    regular.append(dict(regularization_ratio=0.,real_over_omega2=zero['real_over_omega2'],imag_over_omega=zero['imag_over_omega']))
    export('Schwarzschild_regularization_limit',regular,r'Bardeen axial limit at $M\omega=0.001$.',[r'$\ell_B/\ell_{\rm ext}$',r'$\Re\Delta b/(M\omega)^2$',r'$\Im b/(M\omega)$'])
    export('Schwarzschild_analytic_coefficients',[
        dict(quantity='Finite full-profile coefficient in log(r/2M)',value=4384/75),
        dict(quantity='Canonical finite coefficient',value=4384/75-(128/5)*math.log(2)),
        dict(quantity='Source logarithmic coefficient',value=128/5),
        dict(quantity='Leading dissipative coefficient',value=64/5)],'Analytic Schwarzschild coefficients in the stated conventions.')
    with (OUT/'metric_prescriptions_complex.csv').open('w',newline='') as h:
        w=csv.DictWriter(h,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    doc = [
        r'\documentclass{article}', r'\usepackage[margin=0.65in]{geometry}',
        r'\usepackage{amsmath,graphicx}', r'\begin{document}', r'\setcounter{table}{3}',
    ]
    doc.extend(r'\input{' + table + '.tex}' for table in MANUSCRIPT_TABLES)
    doc.append(r'\end{document}')
    (OUT/'all_tables.tex').write_text('\n'.join(doc)+'\n')
    print('Exported the manuscript table data.')
if __name__=='__main__':main()
