"""Vector chart layouts for manuscript aggregates and factor states."""
from pathlib import Path
import json

import numpy as np
import pandas as pd

from .figures import Canvas
from .statistics import PERIODS, differences, monthly_paths

BLUE, ORANGE, GREEN = (.12,.47,.71), (1.,.5,.05), (.17,.63,.17)


def polygon(canvas, points, color):
    canvas.commands.append(' '.join(map(str, color))+' rg '+f'{points[0][0]:.3f} {points[0][1]:.3f} m '+
                           ' '.join(f'{x:.3f} {y:.3f} l' for x,y in points[1:])+' h f')


class Axes:
    def __init__(self, canvas, bounds, xlim, ylim, title):
        self.canvas,self.bounds,self.xlim,self.ylim=canvas,bounds,xlim,ylim
        x,y,w,h=bounds
        canvas.line([(x,y+h),(x,y),(x+w,y),(x+w,y+h),(x,y+h)],weight=.4)
        canvas.text(x,y+h+10,title,8)
        for fraction in (0,.5,1):
            value=ylim[0]+fraction*(ylim[1]-ylim[0])
            canvas.text(x-29,y+h*fraction-2,f'{value:.1f}',6)
        if ylim[0] <= 0 <= ylim[1]:self.line([xlim[0],xlim[1]],[0,0],(.6,.6,.6),.4)

    def point(self,x,y):
        a,b,w,h=self.bounds
        return a+(float(x)-self.xlim[0])*w/(self.xlim[1]-self.xlim[0]),b+(float(y)-self.ylim[0])*h/(self.ylim[1]-self.ylim[0])

    def line(self,x,y,color,weight=.8,markers=False):
        points=[self.point(a,b) for a,b in zip(x,y)]
        if not np.isfinite(points).all():raise ValueError('Nonfinite chart coordinate')
        self.canvas.line(points,color,weight)
        if markers:
            for a,b in points:polygon(self.canvas,[(a-1.5,b-1.5),(a+1.5,b-1.5),(a+1.5,b+1.5),(a-1.5,b+1.5)],color)

    def shade(self,x,low,high,color):
        points=[self.point(a,b) for a,b in zip(x,low)]+[self.point(a,b) for a,b in reversed(list(zip(x,high)))]
        polygon(self.canvas,points,tuple(.86+.14*v for v in color))

    def vertical(self,x):
        self.line([x,x],self.ylim,(.5,.5,.5),.4)

    def ticks(self,values):
        for value in values:
            x,y=self.point(value,self.ylim[0]);self.canvas.text(x-4,y-12,str(value),6)

    def label(self,text):
        x,y,w,h=self.bounds;self.canvas.text(x,y-27,text,7)


def limits(values,zero=True):
    values=np.asarray(values,dtype=float)
    if not np.isfinite(values).all():raise ValueError('Nonfinite chart range')
    low,high=values.min(),values.max()
    if zero:low,high=min(0,low),max(0,high)
    margin=max((high-low)*.08,.05)
    return low-margin,high+margin


def grids(output,sources=False):
    selection=json.loads(Path('results/buffer/selected_width.json').read_text())
    canvas=Canvas(468,380 if sources else 215)
    for column,period in enumerate(('training','validation')):
        frame=pd.read_csv(f'results/buffer/{period}_grid.csv')
        rebuilt=frame.loc[frame.scenario.eq('rebuilt_pool43')].set_index('width').sort_index()
        if sources:
            archive=frame.loc[frame.scenario.eq('archive_pool43')].set_index('width').sort_index()
            for row,metric in enumerate(('gross_delta_bps','net_delta_bps')):
                axis=Axes(canvas,(42+230*column,225-175*row,180,120),(0,25),limits([*rebuilt[metric],*archive[metric]]),period.title()+' '+('gross' if row==0 else 'net'))
                for data,source,color in ((rebuilt,'rebuilt',BLUE),(archive,'archive',ORANGE)):
                    axis.line(data.index,data[metric],color,markers=True)
                    k=selection[source+'_pool43']['maximum_mean'];axis.vertical(k)
                axis.ticks([0,5,9,13,17,21,25]);axis.label('Band width k')
        else:
            axis=Axes(canvas,(42+230*column,50,180,120),(0,25),limits([*rebuilt.net_ci_low_bps,*rebuilt.net_ci_high_bps,*rebuilt.gross_delta_bps]),period.title())
            axis.shade(rebuilt.index,rebuilt.net_ci_low_bps,rebuilt.net_ci_high_bps,ORANGE)
            for metric,color in (('gross_delta_bps',BLUE),('net_delta_bps',ORANGE)):
                axis.line(rebuilt.index,rebuilt[metric],color,markers=True)
            axis.line(rebuilt.index,rebuilt.net_delta_bps-rebuilt.gross_delta_bps,GREEN,markers=True)
            axis.vertical(selection['rebuilt_pool43']['maximum_mean']);axis.ticks([0,5,9,13,17,21,25]);axis.label('Band width k')
    canvas.text(42,10,'Blue: gross / rebuilt. Orange: net / archive. Green: saved cost.',7)
    canvas.save(output)


DIVERGING = ((5, 48, 97), (33, 102, 172), (67, 147, 195), (146, 197, 222), (209, 229, 240), (247, 247, 247),
             (253, 219, 199), (244, 165, 130), (214, 96, 77), (178, 24, 43), (103, 0, 31))


def diverging_palette():
    """256 colors from blue through white to red, interpolated linearly between eleven anchors."""
    anchors = np.array(DIVERGING, dtype=float)
    positions = np.linspace(0, 1, len(anchors))
    grid = np.linspace(0, 1, 256)
    return np.stack([np.interp(grid, positions, anchors[:, channel]) for channel in range(3)], axis=1).round()


def heat(output):
    frame = monthly_paths()
    widths = sorted(frame.width.unique())[1:]
    canvas = Canvas(468, 548)
    grids = {period: pd.read_csv(f'results/buffer/{period}_grid.csv').query("scenario == 'rebuilt_pool43'").set_index('width')
             for period in ('training', 'validation')}
    summaries = [(period, differences(frame, 'rebuilt_pool43', first, last)) for period, first, last in PERIODS]
    for period, data in grids.items():
        summaries.append((period.title(), pd.DataFrame({'gross': data.gross_delta_bps, 'net': data.net_delta_bps,
                                                         'saved': data.net_delta_bps-data.gross_delta_bps})))
    palette = diverging_palette()
    left, width, height, rows, columns = 62.0, 373.0, 125.0, len(summaries), len(widths)
    panels = (('gross', 'A  Gross difference'), ('saved', 'B  Saved cost (10 basis points per unit of turnover)'), ('net', 'C  Net difference'))
    for index, (metric, title) in enumerate(panels):
        bottom = 392.0-182*index
        matrix = np.array([[float(data.loc[width_, metric]) for width_ in widths] for _, data in summaries])
        limit = np.abs(matrix).max()
        scaled = np.rint((matrix/limit+1)/2*255).astype(np.uint8)
        raster = np.kron(scaled, np.ones((85, 167), dtype=np.uint8))
        canvas.image(left, bottom, width, height, raster, palette)
        bar = np.repeat(np.arange(255, -1, -1, dtype=np.uint8)[:, None], 39, axis=1)
        canvas.image(left+width+8, bottom, 7.0, height, np.repeat(bar, 3, axis=0)[:765], palette)
        canvas.text(left, bottom+height+8, title+' (basis points per month)', 8)
        cell_width, cell_height = width/columns, height/rows
        for row, (label, _) in enumerate(summaries):
            top = bottom+height-row*cell_height
            canvas.text(left-6-3.4*len(label.replace('--', '-')), top-cell_height/2-2, label.replace('--', '-'), 7)
            for column in range(columns):
                canvas.text(left+column*cell_width+cell_width/2-7, top-cell_height/2-2, f'{matrix[row, column]:.1f}', 5.6)
        divider = bottom+height-7*cell_height
        canvas.line([(left, divider), (left+width, divider)], (0, 0, 0), .8)
        canvas.line([(left, bottom), (left, bottom+height), (left+width, bottom+height), (left+width, bottom), (left, bottom)], weight=.4)
        for column, width_ in enumerate(widths):
            canvas.text(left+column*cell_width+cell_width/2-3.5, bottom-10, str(width_), 7)
        canvas.text(left+width/2-25, bottom-21, 'Band width k', 8)
    canvas.save(output)


def band(output):
    spells=pd.read_csv('results/paper_spells.csv').query("source == 'rebuilt' and width == 9")
    profile=pd.read_csv('results/paper_profile.csv').query("source == 'rebuilt' and width == 9").sort_values('share_in_band_pct')
    counts=spells.length.clip(upper=8).value_counts().reindex(range(1,9),fill_value=0)
    share=100*counts/counts.sum();canvas=Canvas(468,215)
    left=Axes(canvas,(42,50,180,120),(.5,8.5),(0,max(share)*1.1),'A  Spell length (months)')
    for k,value in share.items():
        points=[left.point(k-.35,0),left.point(k+.35,0),left.point(k+.35,value),left.point(k-.35,value)];polygon(canvas,points,BLUE)
    left.ticks(list(range(1,9)));left.label('Share of all spells (%)')
    right=Axes(canvas,(278,50,175,120),(0,len(profile)),(0,max(profile.share_in_band_pct)*1.1),'B  Factors sorted by band share')
    right.line(range(len(profile)),profile.share_in_band_pct,ORANGE,markers=True)
    right.line([0,len(profile)],[900/len(profile)]*2,(.5,.5,.5));right.label('Share of eligible months in band (%)')
    canvas.save(output)


def profile(output):
    data=pd.read_csv('results/paper_scatter.csv').query('width == 9');canvas=Canvas(468,215)
    for index,(field,title) in enumerate((('archive_band_pct','A  Time in band'),('return_noise_pct','B  Factor return noise'))):
        axis=Axes(canvas,(42+230*index,50,180,120),limits(data[field]),limits(data.disagreement_pct),title)
        for row in data.itertuples():
            x,y=axis.point(getattr(row,field),row.disagreement_pct);polygon(canvas,[(x-1.5,y-1.5),(x+1.5,y-1.5),(x+1.5,y+1.5),(x-1.5,y+1.5)],BLUE if index==0 else ORANGE)
        if index:
            for row in data.nlargest(3,'disagreement_pct').itertuples():
                x,y=axis.point(row.return_noise_pct,row.disagreement_pct);canvas.text(x+3,y+3,row.factor,5)
        axis.label('Band share (%)' if index==0 else '100 x (1 - factor return correlation)')
    canvas.text(42,10,'Vertical axis: side disagreement among jointly eligible months (%)',7);canvas.save(output)


def gap(output):
    frame=monthly_paths();scope=frame.loc[frame.scenario.isin(['rebuilt_pool43','archive_pool43'])]
    delta={};levels={}
    for source in ('rebuilt','archive'):
        data=scope.loc[scope.scenario.eq(source+'_pool43')].pivot(index='yyyymm',columns='width',values='net_return')*10000
        levels[source]=data;delta[source]=data.sub(data[0],axis=0)
    noise=pd.read_csv('results/paper_noise.csv').set_index('width');widths=noise.index.to_numpy();canvas=Canvas(468,215)
    left=Axes(canvas,(42,50,180,120),(1,25),(0,1),'A  Buffer minus normal strategy')
    left.shade(widths,noise.low,noise.high,ORANGE);left.line(widths,[delta['rebuilt'][k].corr(delta['archive'][k]) for k in widths],BLUE,markers=True);left.line(widths,noise['mean'],ORANGE,markers=True);left.ticks([1,5,9,13,19,25]);left.label('Observed blue; simulated orange')
    sd=delta['archive'][widths].std();sdgap=(delta['rebuilt'][widths]-delta['archive'][widths]).std()
    right=Axes(canvas,(278,50,175,120),(1,25),limits([*sd,*sdgap]),'B  Difference and source-gap spreads')
    right.line(widths,sd,BLUE,markers=True);right.line(widths,sdgap,ORANGE,markers=True);right.ticks([1,5,9,13,19,25]);right.label('Standard deviation (basis points)')
    canvas.save(output)
