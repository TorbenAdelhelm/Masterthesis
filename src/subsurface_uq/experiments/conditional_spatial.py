"""Bounded display-grid moments for independent conditional pilot groups."""
from pathlib import Path
import numpy as np
from ..visualization.field_quantiles import Moments,raster
from ..visualization.spatial_explorer import selection_geometry
from ..visualization.spatial_region import GridGeometry


class SpatialPilot:
    def __init__(self,plan):
        self.plan=plan;self.grid=GridGeometry(tuple(plan['input_shape']),tuple(plan['output_shape']),float(plan['cell_size_m']))
        size=int(plan.get('spatial_preview_size',96))
        if not 16<=size<=192:raise ValueError('Pilot spatial map size must be 16–192')
        self.coordinates={}
        for domain,shape in [('input',self.grid.input_shape),('output',self.grid.output_shape)]:
            self.coordinates[domain]=[np.linspace(0,n-1,min(size,n)).astype(int) for n in shape]
        _,self.bbox,self.mask=selection_geometry(plan['selection'],self.grid,'output')
        self.results=[];self.start_outer()

    def start_outer(self):
        self.current={k:Moments(tuple(len(v) for v in coords)) for k,coords in self.coordinates.items()}

    def set_input_law(self,system,readings):
        rr,cc=np.meshgrid(*self.coordinates['input'],indexing='ij');queries=np.column_stack((rr.ravel(),cc.ravel()))
        mean,variance=system.moments(system.features(queries),readings)
        self.input_mean=mean.reshape(rr.shape);self.input_variance=variance.reshape(rr.shape)

    def add(self,logs,temperature):
        r0,r1,c0,c1=self.bbox;mode=self.plan['settings']['reference_mode'];ref=self.plan['fixed_reference_C']
        if mode=='draw_mean':ref=float(temperature[r0:r1,c0:c1][self.mask].mean(dtype=float))
        ri,ci=self.coordinates['input'];ro,co=self.coordinates['output'];raw=np.asarray(temperature[np.ix_(ro,co)])
        out=raw-np.asarray(ref,dtype=raw.dtype) if mode in {'background','custom'} else raw.astype(float)-ref
        self.current['input'].add(logs[np.ix_(ri,ci)],np.inf);self.current['output'].add(out,np.inf)

    def finish_baseline(self):
        self.baseline={k+'_sd':v.fields()['sd'] for k,v in self.current.items()}
        self.baseline.update({k+'_mean':v.mean.copy() for k,v in self.current.items()})
        self.baseline['input_sd']=np.sqrt(self.input_variance);self.baseline['input_mean']=self.input_mean

    def start_level(self,observation):
        self.sums={};self.outer_count=0;rr,cc=self.coordinates['input']
        variance=self.input_variance-observation['covariance'][np.ix_(rr,cc)]**2/observation['variance']
        if variance.min() < -1e-9:raise ArithmeticError('Negative analytic conditional input variance')
        self.level_input_sd=np.sqrt(np.maximum(variance,0.))

    def finish_outer(self):
        for domain,state in self.current.items():
            for key,value in [('variance',state.m2/(state.n-1)),('mean',state.mean)]:
                name=domain+'_'+key
                if name not in self.sums:self.sums[name]=np.zeros_like(value)
                self.sums[name]+=value
        self.outer_count+=1

    def finish_level(self):
        self.results.append({key.replace('variance','sd'):np.sqrt(np.maximum(value/self.outer_count,0.)) if key.endswith('variance') else value/self.outer_count for key,value in self.sums.items()})
        self.results[-1]['input_sd']=self.level_input_sd;self.results[-1]['input_mean']=self.input_mean

    def write(self,folder):
        from matplotlib import colormaps
        folder=Path(folder);maps={};arrays={};scales={};rows=[self.baseline,*self.results]
        for row in rows:
            for domain in ['input','output']:row[domain+'_sd_change']=row[domain+'_sd']-self.baseline[domain+'_sd']
        for key in self.baseline:
            is_sd=key.endswith('sd');change=key.endswith('change');lo=0. if is_sd else min(float(x[key].min()) for x in rows);hi=max(float(x[key].max()) for x in rows)
            if change:hi=max(abs(lo),abs(hi),1e-12);lo=-hi
            if hi<=lo:hi=lo+max(1e-12,abs(lo)*1e-8)
            scales[key]=dict(limits=[lo,hi],unit='log10(k/m²)' if key.startswith('input') else '°C',palette=[list(colormaps['Blues' if is_sd else 'coolwarm'](v)) for v in np.linspace(0,1,17)])
        def write_row(name,row):
            descriptors={}
            for key,a in row.items():
                filename=f'{name}-{key}.png';spec=scales[key];raster(folder/filename,a,spec['limits'],'Blues' if key.endswith('sd') else 'coolwarm')
                descriptors[key]=dict(file=filename,**spec);arrays[name+'_'+key]=a.astype(np.float32)
            return descriptors
        maps['baseline']=write_row('baseline',self.baseline);maps['results']=[write_row(f'conditional-{i}',row) for i,row in enumerate(self.results)]
        maps['coordinates']={k:[v.tolist() for v in c] for k,c in self.coordinates.items()}
        maps['definition']='Input SD follows exact analytic Gaussian conditioning. Output conditional SD = sqrt(mean over future readings of within-reading sample variance), not the SD of pooled draws. SD-change maps subtract the fresh baseline; positive estimated output changes can reflect Monte Carlo error. Numerical arrays are display-grid statistics; no full ensembles retained.'
        for k,c in self.coordinates.items():arrays[k+'_rows']=c[0];arrays[k+'_columns']=c[1]
        np.savez_compressed(folder/'spatial_products.npz',**arrays)
        return maps
