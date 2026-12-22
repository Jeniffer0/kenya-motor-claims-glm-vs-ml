import os
ROOT = os.path.dirname(os.path.abspath(__file__))
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
plt.rcParams.update({'font.family':'sans-serif','font.sans-serif':['Arial','Liberation Sans','DejaVu Sans']})
fig,ax=plt.subplots(figsize=(10.6,4.6)); ax.set_xlim(0,10.6); ax.set_ylim(0,4.6); ax.axis('off')
boxes=[(0.3,2.7,'1. Extract','IRA workbooks,\n2022 to 2025'),(2.75,2.7,'2. Harmonise','units, insurer names'),
       (5.2,2.7,'3. Quality checks','screening rules, repeats,\nisolation forest'),(7.65,2.7,'4. Build datasets','A: frequency, amount\nB: loss ratios'),
       (7.65,0.4,'5. GLMs','Poisson, NB, elastic net,\nGamma; credibility'),(5.2,0.4,'6. ML models','random forest,\nXGBoost'),
       (2.75,0.4,'7. Validate','2025 holdout,\ninsurer-grouped CV'),(0.3,0.4,'8. Test, interpret','bootstrap, size groups,\nSHAP, stability')]
W,H=2.05,1.25
for i,(x,y,t,s) in enumerate(boxes):
    ax.add_patch(FancyBboxPatch((x,y),W,H,boxstyle='round,pad=0.02,rounding_size=0.08',fc='white',ec='black',lw=3.2 if i==7 else 1.6))
    ax.text(x+W/2,y+H*0.68,t,ha='center',va='center',fontsize=10.5,fontweight='bold')
    ax.text(x+W/2,y+H*0.3,s,ha='center',va='center',fontsize=8.2,color='#333333')
kw=dict(arrowstyle='->',lw=1.8,color='black',mutation_scale=16)
for x in (2.35,4.8,7.25): ax.annotate('',xy=(x+0.38,3.32),xytext=(x+0.02,3.32),arrowprops=kw)
for x in (7.25,4.8,2.35): ax.annotate('',xy=(x+0.02,1.02),xytext=(x+0.38,1.02),arrowprops=kw)
ax.annotate('',xy=(8.675,1.67),xytext=(8.675,2.68),arrowprops=kw)
ax.text(8.8,2.17,'unit check and\ndata versions',fontsize=9.5,style='italic',va='center')
os.makedirs(os.path.join(ROOT, 'figures'), exist_ok=True)
fig.savefig(os.path.join(ROOT, 'figures', 'figure1_pipeline.png'),dpi=220,bbox_inches='tight')
