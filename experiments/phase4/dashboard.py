from report import *
import shutil
VIEW=R.parent/'view/v2';A=VIEW/'assets';A.mkdir(exist_ok=True,parents=True)
BASE='../../12_12_phase4/';docs='QA_深度答疑与全流程拆解.md'
def main():
    metrics=read('metrics.csv');au=read('auc_summary.csv');sc=lambda pool,reader:next(r for r in au if r['pool']==pool and r['reader']==reader and r['group']=='all');q=sc('CleanReader','Qwen30B');ds=sc('Clean150','DeepSeek');sumry=json.loads((R/'summary.json').read_text())
    titles=['同一张难度图，三档外部 Agent 的通过率阶梯','公开五百题与独立四百题的误差和排序','七档受控配置与六档跨 Harness 漂移','三十道公共题、十道动态题与整卷校准','换成开源阅卷人后，哪些信号保留？','只看首轮信息能迁移到多轮任务吗？']
    cap=['每份图只读一次。左右分别显示分位通过率与 67 个提交的逐题 AUROC。','K=20、40、60。Rest400 的微小点差请结合配对区间判断。','两种受控池均用 62 个公开提交训练热启动模型，图中展示三个最紧预算。','同一列对应同一题。右图每点是一个提交，橙色为总分前十五。','同一批 150 道题、同一批 67 个提交和冻结超参，改变阅卷人。','两个新基准均有真实逐题矩阵。BFCL 的分数估计并未优于均匀抽题。']
    for fig in FIGS:shutil.copyfile(R/(fig+'.png'),A/(fig+'.png'))
    shutil.copyfile(VIEW.parent/'v1/assets/03_pareto.png',A/'phase2_pareto.png')
    qa=f'''# 审查问答与端到端复现

[看板](index.html) · [研究脉络](README.md) · [阶段四报告]({BASE}report.md) · [前阶段 13 问原文](../v1/QA_深度答疑与全流程拆解.md)

## 输入、抽题与计分

1. **谁在读？** SWE 主实验使用一次性 DeepSeek 5-call 仓库图。开源替换实验让离线 Qwen 单独读取 Clean150。新 benchmark 只向阅卷人提供独立初始快照。
2. **哪些信息可见？** SWE 读公开 Issue 与 base commit。BFCL 读第一轮用户文本和初始允许调用的工具文档。Terminal 读任务指令。读题程序与恢复真值的程序分离。开发时未改变阶段三冻结的路由参数。
3. **如何从地图得到分数？** 每题有领域、难度秩。先取 75% 公共代表题，用通过数拟合能力，再选择对当前能力曲线有区分度且分散的余题。最后利用 K 个真实结果和全卷题目分布求积分。[路由记录]({BASE}routes.csv)
4. **是不是都应该用双视图？** 这是 SWE 默认。Public500 的三个 K 上误差点估计较三视图低，单次配对检验并不都显著。Strict500 有反例。[全部比较及 Holm p]({BASE}paired.csv)
5. **旗舰 Agent 会不会被读题器压住？** 25 个真实分数 >70% 的提交单题可分辨；表中同时给出未测题残差与绝对误差。阅卷人在同一张 500 题卷上的真实能力未知。[旗舰表]({BASE}flagships.csv)
6. **0.1641 与 0.1585 为什么同时出现？** 前者使用整卷 500 题的无标签秩，后者只使用开发 100 题的秩；相关目标均限于 17 个开发提交的题对 Hamming 距离。
7. **为什么公开与受控的 gp-IRT 不能混看？** 公开按提交五折，受控主表是 62→7 外推。另提供 7 档与 6 档各自五折作为样本很小的补充。[完整表]({BASE}tables.md)
8. **为什么同时保存两种 Qwen 解析？** 自然输出常有解释后接整数。严格全文与独立数值行分别审计，零值和缺失分开，可复核每题。真正独立的 Qwen 图也自行读取仓库主模块。[解析审计]({BASE}reader_parsing.csv)
9. **同一任务重复执行如何配对？** Terminal 一格取排序最前的显式有分数 trial，顺序只用 trial ID 的哈希。未评分异常不填零；逐题显式均值和第二个 trial 单列作敏感性检查。
10. **为什么多轮 benchmark 的排名可以较高而 AUROC 接近随机？** K 道实做的对错已携带能力信息。卷内“哪题难”和卷间“谁更强”衡量不同对象。BFCL 很多题有相同首轮文本与工具集；后续暴露的信息没有进入画像。
11. **外推边界？** SWE 5-call 与新基准 1-call 的信息预算不同。Clean150 已在前阶段揭盲。仅凭这三个试卷无法得出跨所有任务类别或框架均有效的结论。
12. **怎样复核？** [脚本入口](../../../../Read2Score/experiments/phase4/README.md) · [哈希、预算和链接核验]({BASE}checks.json)。
'''
    (VIEW/docs).write_text(qa)
    hist=[('第 0 幕 · 提示词试探','Django 与 Astropy 各有一次不探索即答 0。强惩罚下的保守退缩，不能当成题面足以辨难度的证据。','../../12_10/report.md'),('第 1 幕 · 六组读题预算','first100 实测 85%。A2 估 86.41%，96 道非截断题均值高达 90.01%；B1 估 83.00%，花费 ¥3.00。短仓库阅读开始分出难度，均匀锚点 PPI 未赢得同成本对决。','../../12_10/report.md'),('第 2 幕 · 能力梯度与静态数学','同底模改变解题预算和思考模式，实际通过率从 85% 降到 55%，纯自评没跟上。MATH 高思考自评消耗实际解题思考量的 98.2%。','../../12_11_phase2/report.md'),('第 3 幕 · 公共榜单与自适应抽样','把逐题难度与 Agent 能力分开。建成 500 题画像、67 个公开提交矩阵，并修复两个本地工具协议。公开榜单 500 题的外部平均 AUROC 达 0.743。','../../12_11_phase3/report.md')]
    summary=f'Clean150 上 DeepSeek 与 Qwen 的平均 AUROC 分别为 {w(ds["mean"],3)} 和 {w(q["mean"],3)}。BFCL 与 Terminal 采用单调用初始阅卷，平均 AUROC 为 {w(sc("BFCL800","DeepSeek")["mean"],3)}、{w(sc("Terminal89","DeepSeek")["mean"],3)}。'
    md='# Read2Score 全流程审查看板 v2\n\n[交互看板](index.html) · [审查问答]('+docs+') · [阶段四正式报告]('+BASE+'report.md)\n\n'+'\n\n'.join('## '+h+'\n\n'+s+' [历史报告]('+u+')' for h,s,u in hist)+'\n\n## 第 4 幕 · 开源阅卷人消融与跨 Benchmark 泛化实测\n\n'+summary+'\n\n'+table(['面板','核查重点'],[['['+t+'](assets/'+f+'.png)',c] for t,c,f in zip(titles,cap,FIGS)])+'\n[全部正式表格]('+BASE+'tables.md) · [完整数据]('+BASE+'metrics.csv) · [配对检验]('+BASE+'paired.csv) · [复核结果]('+BASE+'checks.json)\n'
    (VIEW/'README.md').write_text(md)
    def safe(s):return html.escape(s,quote=True)
    hist_html=''.join(f'<article><a href="{u}"><b>{h}</b></a><p>{s}</p></article>' for h,s,u in hist)
    figs=''.join(f'<figure id="fig{i}"><a href="assets/{f}.png"><img loading="lazy" src="assets/{f}.png" alt="{safe(t)}"></a><figcaption><b>图 {i}　{t}</b><p>{c}</p><a href="{BASE}{f}.pdf">矢量 PDF</a></figcaption></figure>' for i,(f,t,c) in enumerate(zip(FIGS,titles,cap),1))
    page='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Read2Score · 阶段四审查看板</title><style>
*{box-sizing:border-box}body{margin:0;font:16px/1.7 system-ui,sans-serif;color:#1c3040;background:#f5f8fa}main,header>div,nav>div{max-width:1180px;margin:auto;padding:1.3rem clamp(1rem,4vw,3rem)}header{background:#12354a;color:#fff}header small{letter-spacing:.14em;color:#adcfd6}h1{font-size:clamp(2rem,4vw,3.3rem);line-height:1.2;margin:.6rem 0}header p{max-width:65ch;color:#d9e9ec}nav{background:#fff;border-bottom:1px solid #d9e1e5}nav a{display:inline-block;margin-right:1rem}a{color:#075e78;text-underline-offset:3px}h2{margin:2rem 0 .6rem}article,figure,.panel{border:1px solid #d8e1e4;background:#fff;border-radius:10px;padding:1rem}.history{display:grid;grid-template-columns:repeat(auto-fit,minmax(200px,1fr));gap:.6rem}p{margin:.45rem 0}.summary{border-left:4px solid #008576;background:#e4f3f1;padding:1rem}.scroll{overflow:auto}table{width:100%;border-collapse:collapse;font-variant-numeric:tabular-nums;font-size:.9rem}th,td{padding:.45rem;border-bottom:1px solid #e1e8eb;text-align:right;white-space:nowrap}th:first-child,td:first-child{text-align:left}th{color:#425b68}tr.primary{background:#e5f4ef;font-weight:650}select{padding:.5rem;margin:.3rem .8rem .65rem .3rem;font-size:1rem}figure{margin:1rem 0}figure img{display:block;width:100%;height:auto}figcaption p,small{color:#476472}.links a{margin-right:1rem}footer{padding:2rem 0}header small{color:#bdd8df}</style>
<header><div><small>READ2SCORE　/　研究审查　/　V2</small><h1>读一次试卷，能评多少种 Agent？</h1><p>追踪难度排序、少量实做估分与跨任务迁移。点估计、配对区间和反例使用同一份冻结数据。</p></div></header><nav><div><a href="#history">前四幕</a><a href="#phase4">第 4 幕</a><a href="#compare">按题池查表</a><a href="#fig5">开源阅卷人</a><a href="#fig6">跨 Benchmark</a><a href="QA_深度答疑与全流程拆解.md">审查问答</a></div></nav><main>'''
    page+=f'<h2 id="history">从纯自评走到少量实做</h2><section class="history">{hist_html}</section><h2 id="phase4">第 4 幕　开源阅卷人与跨 Benchmark 泛化实测</h2><div class="summary">{summary}</div><h2 id="compare">同一实做预算下的表现</h2><section class="panel"><label>题池<select id="pool"></select></label><label>实做题数<select id="budget"></select></label><p id="status"></p><div class="scroll"><table><thead><tr><th>方法</th><th>MAE pp [95% CI]</th><th>RMSE pp [95% CI]</th><th>τ-b [95% CI]</th><th>ρ [95% CI]</th></tr></thead><tbody id="rows"></tbody></table></div><p class="links"><a href="{BASE}tables.md">静态全表</a><a href="{BASE}metrics.csv">CSV</a><a href="{BASE}paired.csv">配对显著性</a></p></section>'+figs+f'<footer class="links"><a href="{BASE}report.md">正式报告</a><a href="{BASE}summary.json">JSON</a><a href="{BASE}flagships.csv">旗舰逐项</a><a href="README.md">总览</a><a href="{BASE}checks.json">复核证据</a></footer></main>'
    jsdata=[dict(p=r['pool'],k=int(r['k']),m=clean(r['method']),n=r['n'],items=r['items'],v=[intervals(r,k) for k in MEASURES]) for r in metrics]
    page+='<script id="data" type="application/json">'+json.dumps(jsdata,ensure_ascii=False).replace('<','\\u003c')+'</script>'+'''<script>const dataset=JSON.parse(document.querySelector('#data').textContent),P=document.querySelector('#pool'),K=document.querySelector('#budget'); const add=(s,v)=>s.add(new Option(v,v));for(const p of new Set(dataset.map(r=>r.p)))add(P,p);function update(){K.length=0;for(const k of new Set(dataset.filter(r=>r.p===P.value).map(r=>r.k)))add(K,k);render()}function render(){const rows=dataset.filter(r=>r.p===P.value&&r.k===+K.value);document.querySelector('#status').textContent=rows[0].n+' 个提交　·　'+rows[0].items+' 道题　·　随机方法 1,000 轮';let tb=document.querySelector('#rows');tb.replaceChildren();for(const r of rows){const tr=tb.insertRow();if(r.m.startsWith('双视图 CAT'))tr.className='primary';for(const val of [r.m,...r.v])tr.insertCell().textContent=val}}P.onchange=update;K.onchange=render;update()</script></html>'''
    (VIEW/'index.html').write_text(page)
if __name__=='__main__':main()
