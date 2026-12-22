"""Run the whole analysis in order, from the IRA workbooks in data/ to the
tables in results/ and the figures in figures/.

Usage:  python run_all.py
"""
import os, subprocess, sys, time

ROOT = os.path.dirname(os.path.abspath(__file__))
TAGS = ['base', 'extended', 'corrected', 'noyear', 'nosi', 'no2022', 'noequal']
STEPS = [
    ('Extract tables from the IRA workbooks', ['extract.py']),
    ('Classify insurer records', ['classify.py']),
    ('Build modelling datasets', ['build_data.py']),
    ('Check claim-amount units', ['unitcheck.py']),
    ('Check model implementations', ['test_models.py']),
    ('Fit and validate models (all data versions)', ['evaluate.py'] + TAGS),
    ('Score models and summarise sensitivity', ['sens.py']),
    ('Diagnostics, interpretation and loss ratios', ['analysis.py']),
    ('Figures 2 to 8 and D1', ['figures.py']),
    ('Figure 1', ['fig1.py']),
]

for label, cmd in STEPS:
    t0 = time.time()
    print(f'== {label}: python {" ".join(cmd)}', flush=True)
    r = subprocess.run([sys.executable] + cmd, cwd=ROOT)
    if r.returncode != 0:
        sys.exit(f'Step failed: {label}')
    print(f'   done in {time.time() - t0:.0f} s', flush=True)
print('All steps finished. Results are in results/ and figures in figures/.')
