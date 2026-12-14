"""Render Figure 16 as eight 3D views with continuous colors and no contours."""
import hashlib
import matplotlib.pyplot as plt


def evolution_3d(ob):
    fig,axes=plt.subplots(2,4,figsize=(10.6,5.15))
    fig.subplots_adjust(left=.060,right=.955,bottom=.035,top=.955,wspace=.14,hspace=.04)
    output=[]
    for row,name in enumerate(ob.cases(3)):
        for col,(time,path) in enumerate(ob.states(name)):
            image,metadata=ob.volume_damage(path,3)
            metadata['source_sha256']=hashlib.sha256(path.read_bytes()).hexdigest()
            g=ob.read(path);surface=ob.body_surface(g)
            ax=axes[row,col]
            scene=ob.CACHE/('%s_contour_free_%02d.png'%(name,col))
            meta=ob.render_solid_section(path,scene,display_image=(image,metadata),
                physical_thickness=1.,extra_actors=[ob.body_actor(g)],draw_contours=False,
                visibility_window={'center':[.6,.5,.5],'radius':.156,'purpose':'full sphere visibility; display only'})
            ax.imshow(plt.imread(scene));ax.axis('off')
            if row==0:ax.set_title(r'$t=%.3g$'%time,fontsize=9,pad=2)
            width=ax.get_position().width*fig.get_size_inches()[0]
            meta['colourbar_bbox'][0]=meta['right_frame_edge_bbox'][0]+.065/width
            ob.style.bar_vertical(ax,'RdBu_r',0.,1.,[0.,.5,1.],meta['colourbar_bbox'])
            bounds=surface.GetBounds()
            meta.update({'case':name,'time':time,'row':row,'column':col,'loading_mode':ob.row_label(row),
                'solid_gray_inclusion':True,'sphere_rendering':'complete fitted sphere',
                'sphere_center':[.6,.5,.5],'sphere_radius':.15,'sphere_clipped':False,
                'sphere_surface_z_bounds':[float(bounds[4]),float(bounds[5])],
                'colorbar_pad_inches':.065,'colorbar_panel_width_inches':width,
                'column_title':r'$t=%.3g$'%time,'column_title_shown':row==0,'panel_title':ax.get_title(),
                'composite_views':['three-dimensional solid'],
                'separate_2d_section':False,'data_reflected_or_rotated':False,
                'scene_png_sha256':hashlib.sha256(scene.read_bytes()).hexdigest()})
            output.append(meta)
        cell=axes[row,0].get_position()
        fig.text(.014,(cell.y0+cell.y1)/2.,ob.row_label(row),rotation=90,ha='center',va='center',fontsize=10)
    ob.save(fig,'obstacle_3d_evolution',output)
