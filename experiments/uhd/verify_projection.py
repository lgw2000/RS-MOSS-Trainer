"""Validate the recorded UHD row pipeline against the original RS packet path."""
import json
from statistics import median
from compare import require
from summarize import ROOT, load, pair
from verify_packets import audit, check_match, cache_summary

def verify_dispatch(a,b,width):
    plain = b.copy()
    require(plain.pop('projection_rows', None)==width and plain.pop('row_rejected', None)==0
            and plain.pop('row_calls', None)==126, 'incomplete row dispatch')
    require(a==plain, 'transfer or placement differs')

def matched(gpu, width, name="trow", control="tshared"):
    before, after = control+gpu,name+gpu
    a,b = load(before),load(after)
    summaries = [audit(r, "shared") for r in (a,b)]
    check_match(a,b,())
    for x,y in zip(a['steps'],b['steps'],strict=True):
        verify_dispatch(x['transfer'],y['transfer'],width)
    out=pair(before,after)
    require(out['final_parameters']['names_and_bytes']==504, 'not all LoRAs were checked')
    raw = 'traw'+gpu
    audit(load(raw), "raw")
    out['raw_reference']=pair(raw, after)
    require(out['raw_reference']['final_parameters']==out['final_parameters'],
            'different raw reference')
    out['panel_rows']=width
    out['runs']={}
    for label,r,stats in zip((before,after),(a,b),summaries,strict=True):
        out['runs'][label]=dict(steps=[s['seconds'] for s in r['steps']],mean_s=r['mean'],
                                 wire_GiB=stats["total_transfer_GiB"],
                                 peak_MiB=r['peak_MiB'],cache=cache_summary(r,label))
    return out


def measurements(values, n):
    from math import isfinite
    require(len(values)==n and all(isfinite(t) and t > 0 for t in values),
            'missing or invalid measurement')
    return median(values)


def paired_summary(data, gpu, rows, expected_pairs=24):
    n = data['pairs']
    require(n == expected_pairs and data['warmup_pairs'] == 4 and rows == data['rows']
            and data['gpu'] == gpu, 'unexpected paired experiment')
    cases = data['cases']
    expected = [(2*rows+1,None,k,True) for k in 'qkv'] + [
        (m,i,k,False) for m,i in ((32414,18),(32415,41)) for k in 'qkv']
    require([(c['m'],c['layer'],c['key'],c['fallback']) for c in cases] == expected,
            'missing or duplicate paired experiment')
    totals = [0.,0.]
    wins = 0
    times = []
    for c in cases:
        size = c['m']*3072*2
        if c['fallback']:
            require(c['packet_bytes'] == size and not any(k in c for k in ('control_ms','rows_ms')),
                    'missing raw fallback or unexpected timing')
            continue
        require(0 < c['packet_bytes'] < size, 'not packed')
        x,y = c['control_ms'],c['rows_ms']
        a,b = measurements(x,n), measurements(y,n)
        w = sum(ty<tx for tx,ty in zip(x,y,strict=True))
        require(c['median_ms']==[a,b] and c['wins']==w, 'paired timing mismatch')
        wins += w
        totals[0] += a
        totals[1] += b
        times.append(dict(m=c['m'],key=c['key'],before_ms=a,after_ms=b,
                          saved_percent=100*(1-b/a),wins=w))
    return dict(cases=times,pairs=n*len(times),wins=wins,raw_fallbacks=3,
                sum_of_medians_ms=totals,saved_percent=100*(1-totals[1]/totals[0]))


def packed_summary(data, gpu, rows, *, compare_decode=False):
    require(data['gpu']==gpu and data['warmup']==3 and data['repeats']==12,
            'wrong packed experiment')
    direct, once = 'direct_128_64_8_1', 'once_128_64_8_1'
    labels = ('full','rows2048',once if compare_decode else 'rows3072',direct)
    totals = dict.fromkeys(labels,0.)
    require([(c['m'],c['layer'],c['key']) for c in data['cases']] ==
            [(32414,18,'q'),(32415,18,'k'),(32415,41,'v')], 'wrong packed shapes')
    for c in data['cases']:
        require(c['n']==c['k']==3072 and c['words']==c['m']*3072
                and c['raw_weight']==2*3072**2 and c['raw_base']==2*c['words']
                and 0<c['weight']<c['raw_weight']
                and 0<c['packet']<c['raw_base'], 'invalid packet size')
        if compare_decode:
            sizes = {name:c['results'][name]['workspace'] for name in labels}
            require(sizes=={'full':c['raw_weight']+c['raw_base'], 'rows2048':c['raw_weight'],
                           once:c['raw_weight'], direct:0}, 'wrong decode workspace')
        for name in labels:
            r=c['results'][name]
            require(r['wrong_base']==r['wrong_out']==0 and r['packet']==c['packet'],
                    'different frozen projection or LoRA sum')
            t=measurements(r['samples'],data['repeats'])
            require(r['median_ms']==t and r['median_wall_ms']==measurements(r['wall_ms'],data['repeats']),
                    'packed timing mismatch')
            totals[name]+=t
    out = dict(sum_of_medians_ms=totals, direct_time_ratio=totals[direct]/totals['full'],
               rows_saved_percent=100*(1-totals['rows'+str(rows)]/totals['full']))
    if compare_decode:
        out.update(once_vs_direct_saved_percent=100*(1-totals[once]/totals[direct]),
                   decode_groups_per_weight=[(c['m']+127)//128 for c in data['cases']])
    return out


def check_edges(record,gpu):
    require(record==dict(gpu=gpu,odd_tail=True,offset=True,partial_block=True,
                         dense_retries=4,rejected=2,signatures=1), 'incomplete edge tests')
    return record


def main():
    report={}
    for idx,width in [('0',2048),('1',3072)]:
        training=matched(idx,width)
        gpu=training['gpu']
        timings=paired_summary(load('paired_rows'+idx),gpu,width)
        packed=packed_summary(load('packed_verify'+idx),gpu,width)
        common = training if width == 2048 else matched(idx,2048,name="tcommon")
        common_data = load('paired_common'+idx)
        require(common_data['torch']==load('tshared'+idx)['torch'] and
                common_data['triton']==load('packed_verify'+idx)['triton'],
                'unexpected benchmark versions')
        paired = paired_summary(common_data,gpu,2048,48)
        edges = check_edges(load('edge_once'+idx),gpu)
        trial, control = load('decode_once'+idx), load('packed_verify'+idx)
        def inputs(record):
            return [{k:v for k,v in c.items() if k!='results'} for c in record['cases']]
        require(all(trial[key]==control[key] for key in ('model','torch','triton')) and
                inputs(trial)==inputs(control), 'different packed benchmark inputs')
        decode = packed_summary(trial,gpu,2048,compare_decode=True)
        report[gpu]=dict(training=training,paired=timings,packed=packed,
                         decode_comparison=decode,
                         common_2048=dict(training=common,paired=paired,edges=edges,
                                          packed=packed_summary(load('packed_verify'+idx),gpu,2048)))
        print(gpu, 'row vs previous %', round(training['saved_percent'],3),
              'paired wins', timings['wins'], 'paired %',round(timings['saved_percent'],3),
              'direct time ratio',round(packed['direct_time_ratio'],3))
        print('2048 rows', 'training %',round(common['saved_percent'],3),
              'paired wins', paired['wins'],'/',paired['pairs'],
              'paired %',round(paired['saved_percent'],3))
        print('once vs direct %',round(decode['once_vs_direct_saved_percent'],3))
    (ROOT/'projection_comparison.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':
    main()
