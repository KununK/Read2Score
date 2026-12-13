"""Figures built only from the same unrounded tables that feed report.md."""
import os
os.environ.setdefault("MPLCONFIGDIR","/tmp/read2score-p2-mpl")
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np

from swe_results import AGENTS, READS

DARK, MID, GRID = "#142d43", "#496177", "#dbe4ed"
BLUE, RED, TEAL, GOLD = "#2363af", "#be4936", "#087e77", "#9a5800"
plt.rcParams.update({"font.family":["Noto Sans CJK JP","DejaVu Sans"], "axes.unicode_minus":False,
                    "font.size":10.5, "text.color":DARK, "axes.labelcolor":DARK, "axes.edgecolor":GRID,
                    "xtick.color":MID,"ytick.color":MID, "axes.spines.top":False,"axes.spines.right":False,
                    "axes.titleweight":"bold","axes.titlesize":13, "axes.titlepad":12, "legend.frameon":False})


def axes(ax):
    ax.set_axisbelow(True)
    ax.grid(axis="y",linewidth=.75,color=GRID)
    ax.tick_params(length=0,pad=6)


def title(fig, text, below):
    fig.text(.05,.947,text, fontsize=19, weight="bold", va="top")
    fig.text(.05,.866,below, fontsize=11, color=MID, va="top")


def save(fig, folder, name):
    fig.savefig(folder / (name+".png"), dpi=165, facecolor="white")
    plt.close(fig)


def annotate(ax, entries):
    """Choose label placements in display units, including coincident agent pairs."""
    ax.figure.canvas.draw()
    tr = ax.transData.transform
    points = np.asarray([tr((x,y)) for x,y,*_ in entries])
    rects = []
    for i, (x,y,label,color) in enumerate(entries):
        w, h = len(label)*6.9 + 4, 16
        def overlaps(box, other):
            return box[0]<other[2] and other[0]<box[2] and box[1]<other[3] and other[1]<box[3]
        candidates = []
        for radius in (16,27,39,55,70):
            for angle in (45,135,-45,-135,0,180,90,-90,25,155,-25,-155):
                theta = np.deg2rad(angle)
                dx,dy = (radius+w*.32)*np.cos(theta),radius*np.sin(theta)
                u,v = points[i]+[dx,dy]
                box = (u-w/2,v-h/2,u+w/2,v+h/2)
                if not (ax.bbox.contains(*box[:2]) and ax.bbox.contains(*box[2:])):
                    continue
                bad = sum(overlaps(box,r) for r in rects)
                bad += sum(overlaps(box,(px-6,py-6,px+6,py+6)) for px,py in points)
                candidates.append((bad,radius,box,dx,dy))
        _,r,box,dx,dy = min(candidates,key=lambda x:x[:2])
        rects.append(box)
        ax.annotate(label,(x,y),xytext=(dx*72/ax.figure.dpi,dy*72/ax.figure.dpi),
                    textcoords="offset points",ha="center",va="center",color=color,fontsize=9,weight="bold",
                    arrowprops=dict(arrowstyle="-",color=color,alpha=.65,lw=.7,shrinkA=0,shrinkB=5),
                    bbox=dict(fc="white",ec="none",pad=.08,alpha=.88),zorder=8)


def calibration(d, folder):
    data = {(r["agent"],r["method"]):r for r in d["swe_main"]}
    ranks = {r["method"]:r for r in d["cross_agent"] if r["family"]=="all"}
    fig, axs = plt.subplots(1,3,figsize=(14,5.7))
    fig.subplots_adjust(left=.061,right=.985,bottom=.17,top=.722,wspace=.18)
    title(fig,"七个 Agent 的自评能否随实测通过率变化？",
          "横轴为官方通过率，纵轴为自评估分。虚线上方代表高估，虚线下方代表低估。每个点对应同一批 100 题。")
    for ax,g,name in zip(axs,READS,("A2 · 仅题面概率","B1 · 仓库二分类","B2 · 仓库概率")):
        axes(ax)
        ax.set(xlim=(-5,105),ylim=(-5,105),xticks=range(0,101,20),yticks=range(0,101,20))
        ax.set_aspect("equal")
        ax.plot([0,100],[0,100],ls="--",lw=1.3,color="#8696a5")
        ax.xaxis.set_major_formatter(PercentFormatter(100,0))
        ax.yaxis.set_major_formatter(PercentFormatter(100,0))
        ax.set_title(f"{name}    MAE {ranks[g]['mae_pp']:.1f} pp",loc="left")
        entries = []
        for j,(tag,nick) in enumerate(zip(AGENTS,("H150","H25","H15","Off","7B","14B","30B"))):
            row = data[tag,g]
            x,y = 100*row["real"],100*row["estimate"]
            color,marker = (BLUE,"o") if j<4 else (RED,"D")
            ax.scatter(x,y,marker=marker,s=67,fc=color,edgecolors="white",lw=1,zorder=5)
            entries.append((x,y,nick,color))
        annotate(ax,entries)
    fig.text(.055,.049,"●  DeepSeek Flash 的四档解题配置，Off 关闭思考", color=BLUE, fontsize=10.5)
    fig.text(.47,.049,"◆  Qwen Coder 的三个本地模型", color=RED,fontsize=10.5)
    fig.text(.768,.049,"同一位置可能有重合点。",fontsize=10,color=MID)
    save(fig,folder,"calibration")


def pareto(d, folder):
    data = {(r["basis"],r["method"]):r for r in d["random_means"]}
    fig,axs = plt.subplots(1,2,figsize=(13.7,6.2))
    fig.subplots_adjust(left=.067,right=.978,bottom=.23,top=.735,wspace=.16)
    title(fig,"读题与随机实做的费用和误差",
          "每个 Agent 先按自身预算匹配随机实做，再对七个 Agent 等权平均。纵轴越低，平均绝对误差越小。")
    for ax,basis,name in zip(axs,("cost","time"),("按 Token 费率折算","按每题累计耗时折算")):
        axes(ax)
        ax.set_title(name,loc="left")
        sub = [data[basis,g] for g in ("b1","b2")]
        ymax = 5*np.ceil((max([r["mae_pp"] for r in d["random_curve"]]+[r["read_ae_pp"] for r in sub])+4)/5)
        xmax = max(100,10*np.ceil(max(100*r["ratio"] for r in sub)/10))
        ax.set(xlim=(-2,xmax+3),ylim=(-1,ymax),xlabel="相对全卷实做的平均预算",ylabel="平均绝对误差（百分点）")
        ax.xaxis.set_major_formatter(PercentFormatter(100,0))
        ax.plot([r["k"] for r in d["random_curve"]],[r["mae_pp"] for r in d["random_curve"]],
                color="#8799a9",lw=1.5,ls="--",zorder=2)
        entries = []
        for r,c in zip(sub,(TEAL,RED)):
            x,y,z,group = r["ratio"]*100,r["read_ae_pp"],r["random_mae_pp"],r["method"].upper()
            ax.plot([x,x],[y,z],color=c,lw=1.6,alpha=.8)
            ax.scatter(x,y,fc=c,ec="white",lw=1.1,s=94,zorder=5)
            ax.scatter(x,z,fc="white",ec=c,lw=2,s=79,marker="s",zorder=5)
            entries.extend([(x,y,f"{group} {y:.1f}",c),(x,z,f"R{group[-1]} {z:.1f}",c)])
        annotate(ax,entries)
    fig.text(.067,.081,"●  B1 / B2 为全卷自评      □  R1 / R2 为逐 Agent 匹配 B1 / B2 的 Random-k      虚线为所有 Agent 采用同一 k 的随机实做参照曲线。",
             color=MID,fontsize=10)
    fig.text(.067,.038,"每题按平均实做成本计价。预算足够时最多实做 100 题，剩余预算不再支出。",color=MID,fontsize=10)
    save(fig,folder,"pareto")


def math_levels(d, folder):
    lookup = {(r["assessment"],r["level"]):r for r in d["math_levels"]}
    fig,axs = plt.subplots(1,3,figsize=(14,6.0))
    fig.subplots_adjust(left=.06,right=.98,bottom=.27,top=.72,wspace=.19)
    title(fig,"MATH-500 逐级难度与估分",
          "每级分别计算实测正确率和自评平均概率。截断或格式无效计零。各面板使用相同的纵轴范围。")
    for ax,groups,name in zip(axs,(("Assess-Think-Full","Assess-Think-Cap1024","Assess-NoThink"),
                                   ("Assess-Self-NoThink",),("Assess",)),
                              ("DeepSeek Flash · 高思考解题","DeepSeek Flash · 关闭思考解题","Qwen2.5-7B · 独立解题")):
        axes(ax)
        ax.set_title(name,loc="left")
        ax.set(xlim=(.8,5.2),ylim=(0,105),xticks=range(1,6),yticks=range(0,101,20),xlabel="官方难度等级")
        ax.yaxis.set_major_formatter(PercentFormatter(100,0))
        lv = range(1,6)
        ax.plot(lv,[100*lookup[groups[0],i]["real"] for i in lv],c=DARK,lw=2.2,marker="s",label="实测正确率")
        for k,g in enumerate(groups):
            label = ("完整思考","思考上限 1,024","关闭思考")[k] if len(groups)>1 else "同配置自评"
            ax.plot(lv,[100*lookup[g,i]["estimate"] for i in lv],ls=("--",":","-.")[k],color=(TEAL,RED,GOLD)[k],
                    lw=2.2,marker=("o","^","D")[k],markerfacecolor="white",markeredgewidth=1.5,label=label)
        ax.legend(ncol=2,loc="upper center",bbox_to_anchor=(.5,-.225),fontsize=9.6,columnspacing=1.2)
    fig.text(.06,.032,"Level 1 至 5 分别有 43、90、105、128、134 题。左图的完整思考自评接近上限，分级精确值见正文。",color=MID,fontsize=10)
    save(fig,folder,"math_levels")
