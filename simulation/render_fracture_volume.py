"""Lit lower-half section rendering, for the 3D plates."""
import numpy as np
import vtk
from vtkmodules.util.numpy_support import vtk_to_numpy,numpy_to_vtk
from paper2_style import display_damage,configure_scene,capture,plt,read,volume_grid,probe_fields,display_vectors,H

ISOSURFACE_LEVELS=[.15,.25,.35,.45,.55,.65,.75,.85]
SOLID_CAMERA={'position':[-3.6,-5.,4.8],'focal_point':[.5,.5,.5],'view_up':[0,0,1],'parallel_scale':.85}
SOLID_COLORBAR_PAD_INCHES=.065

def render_solid_section(path,dest,display_image=None,scalar_range=(0.,1.),phase_image=None,vector_maps=None,
                         physical_thickness=None,extra_actors=None,visibility_window=None,draw_contours=True,lighting=True):
    """A full specimen frame, colored lower-half solid, and central damage cap."""
    image,meta=display_damage(path,3,factor=6) if display_image is None else display_image
    thickness=H if physical_thickness is None else physical_thickness
    image.GetPointData().GetScalars().SetName('damage_display')
    source=volume_grid(read(path));g=vtk.vtkUnstructuredGrid();g.DeepCopy(source)
    coordinates=vtk_to_numpy(g.GetPoints().GetData());coordinates[:,2]/=thickness;g.GetPoints().Modified()
    plane=vtk.vtkPlane();plane.SetOrigin(0,0,.5);plane.SetNormal(0,0,1)
    clip=vtk.vtkClipDataSet();clip.SetInputData(g);clip.SetClipFunction(plane);clip.InsideOutOn();clip.Update()
    skin=vtk.vtkDataSetSurfaceFilter();skin.SetInputConnection(clip.GetOutputPort())
    triangles=vtk.vtkTriangleFilter();triangles.SetInputConnection(skin.GetOutputPort());triangles.Update()
    poly=triangles.GetOutput();points=vtk_to_numpy(poly.GetPoints().GetData())
    cells=vtk_to_numpy(poly.GetPolys().GetConnectivityArray()).reshape(-1,3)
    # Replace the coarse cut cap with the already smoothed scalar section.
    keep=np.flatnonzero(np.any(abs(points[cells,2]-.5)>1.e-6,axis=1))
    ids=vtk.vtkIdList()
    for index in keep:ids.InsertNextId(int(index))
    extract=vtk.vtkExtractCells();extract.SetInputData(poly);extract.SetCellList(ids)
    geometry=vtk.vtkGeometryFilter();geometry.SetInputConnection(extract.GetOutputPort())
    visible_geometry=geometry.GetOutputPort();window=None
    if visibility_window is not None:
        center=np.asarray(visibility_window['center'],dtype=float);radius=visibility_window['radius']
        direction=np.asarray(SOLID_CAMERA['position'])-np.asarray(SOLID_CAMERA['focal_point'])
        direction/=np.linalg.norm(direction);quadratic=np.eye(3)-np.outer(direction,direction)
        linear=-2.*quadratic.dot(center)
        window=vtk.vtkQuadric();window.SetCoefficients(quadratic[0,0],quadratic[1,1],quadratic[2,2],
            2.*quadratic[0,1],2.*quadratic[1,2],2.*quadratic[0,2],*linear,float(center.dot(quadratic).dot(center)-radius**2))
        body_window=vtk.vtkClipPolyData();body_window.SetInputConnection(visible_geometry)
        body_window.SetClipFunction(window);body_window.InsideOutOff();visible_geometry=body_window.GetOutputPort()
    normals=vtk.vtkPolyDataNormals();normals.SetInputConnection(geometry.GetOutputPort())
    normals.SetFeatureAngle(40);normals.SplittingOn();normals.ConsistencyOn();normals.AutoOrientNormalsOn()
    body_mapper=vtk.vtkPolyDataMapper();body_mapper.SetInputConnection(normals.GetOutputPort());body_mapper.ScalarVisibilityOff()
    body=vtk.vtkActor();body.SetMapper(body_mapper);prop=body.GetProperty()
    prop.SetColor(1.,1.,1.);prop.SetOpacity(1.);prop.SetLighting(lighting)
    prop.SetAmbient(.38);prop.SetDiffuse(.70);prop.SetSpecular(.18);prop.SetSpecularPower(42)
    prop.SetInterpolationToPhong()
    nx,ny,nz=image.GetDimensions();scalar=vtk_to_numpy(image.GetPointData().GetScalars()).reshape(nz,ny,nx)
    values=scalar[(nz-1)//2,::2,::2];n=values.shape[0]-1
    yy,xx=np.meshgrid(np.linspace(0,1,n+1),np.linspace(0,1,n+1),indexing='ij')
    section_points=np.column_stack([xx.ravel(),yy.ravel(),np.full(xx.size,.5)])
    _,valid=probe_fields(g,section_points,['damage_raw'],boundary_epsilon=1.e-8)
    grid_ids=np.arange(xx.size).reshape(n+1,n+1)
    faces=np.concatenate([np.column_stack([grid_ids[:-1,:-1].ravel(),grid_ids[:-1,1:].ravel(),grid_ids[1:,1:].ravel()]),
                          np.column_stack([grid_ids[:-1,:-1].ravel(),grid_ids[1:,1:].ravel(),grid_ids[1:,:-1].ravel()])])
    faces=faces[np.all(valid[faces],axis=1)]
    pp=vtk.vtkPoints();pp.SetData(numpy_to_vtk(section_points,deep=True))
    ca=vtk.vtkCellArray();ca.SetData(numpy_to_vtk(np.arange(0,len(faces)*3+1,3,dtype=np.int64),deep=True),
                                  numpy_to_vtk(faces.astype(np.int64).ravel(),deep=True))
    section=vtk.vtkPolyData();section.SetPoints(pp);section.SetPolys(ca)
    arr=numpy_to_vtk(np.ascontiguousarray(values).ravel(),deep=True);arr.SetName('damage_display');section.GetPointData().SetScalars(arr)
    lo,hi=scalar_range
    lut=vtk.vtkLookupTable();lut.SetNumberOfTableValues(256);lut.SetRange(lo,hi)
    for index,colour in enumerate(plt.get_cmap('RdBu_r')(np.linspace(0,1,256))):lut.SetTableValue(index,*colour)
    solid_probe=vtk.vtkProbeFilter();solid_probe.SetInputConnection(visible_geometry);solid_probe.SetSourceData(image)
    solid_probe.Update()
    assert solid_probe.GetOutput().GetPointData().GetArray('damage_display') is not None
    side_values=vtk_to_numpy(solid_probe.GetOutput().GetPointData().GetArray('damage_display'))
    tol=1.e-6*max(abs(lo),abs(hi),1.e-12)
    assert np.isfinite(side_values).all() and side_values.min()>=lo-tol and side_values.max()<=hi+tol
    normals.SetInputConnection(solid_probe.GetOutputPort())
    body_mapper.SetLookupTable(lut);body_mapper.SetScalarRange(lo,hi);body_mapper.ScalarVisibilityOn()
    body_mapper.SetScalarModeToUsePointFieldData();body_mapper.SelectColorArray('damage_display')
    body_mapper.InterpolateScalarsBeforeMappingOn()
    section_mapper=vtk.vtkPolyDataMapper();section_mapper.SetInputData(section)
    if window is not None:
        section_window=vtk.vtkClipPolyData();section_window.SetInputData(section);section_window.SetClipFunction(window)
        section_window.InsideOutOff();section_mapper.SetInputConnection(section_window.GetOutputPort())
    section_mapper.SetLookupTable(lut);section_mapper.SetScalarRange(lo,hi);section_mapper.InterpolateScalarsBeforeMappingOn()
    cap=vtk.vtkActor();cap.SetMapper(section_mapper);cap.GetProperty().LightingOff()
    ren,win=configure_scene();ren.RemoveAllViewProps();ren.RemoveAllLights();ren.SetAutomaticLightCreation(False)
    light_config=[([-3,-4,7],1.15),([4,-2,4],.65),([1,4,6],.65)] if lighting else []
    for position,intensity in light_config:
        light=vtk.vtkLight();light.SetLightTypeToSceneLight();light.SetPosition(*position)
        light.SetFocalPoint(.5,.5,.25);light.SetIntensity(intensity);ren.AddLight(light)
    ren.AddActor(body);ren.AddActor(cap)
    for extra_actor in extra_actors or []:
        if not lighting:extra_actor.GetProperty().LightingOff()
        ren.AddActor(extra_actor)
    contour=vtk.vtkContourFilter();contour.SetInputData(section)
    levels=(ISOSURFACE_LEVELS if phase_image is None else [.5]) if draw_contours else []
    if phase_image is not None:
        phase=vtk_to_numpy(phase_image.GetPointData().GetScalars()).reshape(nz,ny,nx)[(nz-1)//2,::2,::2]
        phase_arr=numpy_to_vtk(np.ascontiguousarray(phase).ravel(),deep=True);phase_arr.SetName('phase_contour')
        section.GetPointData().AddArray(phase_arr);contour.SetInputArrayToProcess(0,0,0,0,'phase_contour')
    for index,level in enumerate(levels):contour.SetValue(index,level)
    line_mapper=vtk.vtkPolyDataMapper();line_mapper.SetInputConnection(contour.GetOutputPort());line_mapper.ScalarVisibilityOff()
    if window is not None:
        contour_window=vtk.vtkClipPolyData();contour_window.SetInputConnection(contour.GetOutputPort())
        contour_window.SetClipFunction(window);contour_window.InsideOutOff();line_mapper.SetInputConnection(contour_window.GetOutputPort())
    line_mapper.SetResolveCoincidentTopologyToPolygonOffset();line_mapper.SetRelativeCoincidentTopologyLineOffsetParameters(0.,-3.)
    lines=vtk.vtkActor();lines.SetMapper(line_mapper);lines.GetProperty().LightingOff()
    lines.GetProperty().SetColor(.14,.19,.23);lines.GetProperty().SetOpacity(.48);lines.GetProperty().SetLineWidth(1.)
    if draw_contours:ren.AddActor(lines)
    if vector_maps is not None:
        gy,gx=np.meshgrid(np.linspace(.075,.925,9),np.linspace(.075,.925,9),indexing='ij')
        vectors,valid=display_vectors(vector_maps,gx,gy);vectors[:,2]/=thickness
        magnitude=np.linalg.norm(vectors,axis=1);maximum=max(float(magnitude[valid].max()),1.e-14)
        valid&=magnitude>.025*maximum;vectors=vectors[valid]*(.065/maximum)
        locations=np.column_stack([gx.ravel(),gy.ravel(),np.full(gx.size,.505)])[valid]
        arrow_points=vtk.vtkPoints();arrow_points.SetData(numpy_to_vtk(locations,deep=True))
        arrows=vtk.vtkPolyData();arrows.SetPoints(arrow_points);arrows.GetPointData().SetVectors(numpy_to_vtk(vectors,deep=True))
        arrow=vtk.vtkArrowSource();glyph=vtk.vtkGlyph3D();glyph.SetInputData(arrows);glyph.SetSourceConnection(arrow.GetOutputPort())
        glyph.SetVectorModeToUseVector();glyph.SetScaleModeToScaleByVector();glyph.SetScaleFactor(1.)
        arrow_mapper=vtk.vtkPolyDataMapper();arrow_mapper.SetInputConnection(glyph.GetOutputPort());arrow_mapper.ScalarVisibilityOff()
        arrow_actor=vtk.vtkActor();arrow_actor.SetMapper(arrow_mapper);arrow_actor.GetProperty().LightingOff()
        arrow_actor.GetProperty().SetColor(.96,.98,1.);ren.AddActor(arrow_actor)
    outline=vtk.vtkOutlineSource();outline.SetBounds(0,1,0,1,0,1)
    outline_mapper=vtk.vtkPolyDataMapper();outline_mapper.SetInputConnection(outline.GetOutputPort())
    border=vtk.vtkActor();border.SetMapper(outline_mapper);border.GetProperty().LightingOff()
    border.GetProperty().SetColor(.17,.2,.25);border.GetProperty().SetLineWidth(1.6);ren.AddActor(border)
    # Keep the four central-section edges in addition to the full outer frame.
    section_frame_points=vtk.vtkPoints()
    for point in [(0,0,.5),(1,0,.5),(1,1,.5),(0,1,.5)]:section_frame_points.InsertNextPoint(*point)
    section_edges=vtk.vtkCellArray();section_edges.InsertNextCell(5)
    for index in [0,1,2,3,0]:section_edges.InsertCellPoint(index)
    section_border=vtk.vtkPolyData();section_border.SetPoints(section_frame_points);section_border.SetLines(section_edges)
    section_border_mapper=vtk.vtkPolyDataMapper();section_border_mapper.SetInputData(section_border)
    section_border_actor=vtk.vtkActor();section_border_actor.SetMapper(section_border_mapper)
    section_border_actor.GetProperty().LightingOff();section_border_actor.GetProperty().SetColor(.17,.2,.25)
    section_border_actor.GetProperty().SetLineWidth(1.5);ren.AddActor(section_border_actor)
    assert bool(prop.GetLighting())==lighting and prop.GetOpacity()==1.
    assert ren.GetLights().GetNumberOfItems()==len(light_config)
    if not lighting:
        scene_actors=ren.GetActors();scene_actors.InitTraversal()
        for _ in range(scene_actors.GetNumberOfItems()):
            assert not scene_actors.GetNextActor().GetProperty().GetLighting()
    bbox=capture(ren,win,dest,camera=SOLID_CAMERA,frame_bounds=(0,1,0,1,0,1),colorbar_edge_pad=0.)
    meta.update({'render_method':'full frame with a scalar-colored opaque lower-half solid and central section',
        'isosurfaces':False,'solid_lower_half':True,'solid_zeta_bounds':[0.,.5],'solid_opacity':1.,
        'upper_half_hidden':True,'actual_mesh_geometry':True,'initial_notch_retained':True,
        'solid_scalar_coloring':True,'solid_scalar_source':'Gaussian-smoothed three-dimensional damage',
        'solid_scalar_range':[float(side_values.min()),float(side_values.max())],
        'frame_bounds':[0.,1.,0.,1.,0.,1.],'upper_frame_retained':True,'section_frame_retained':True,
        'lighting':lighting,'body_lighting':lighting,'section_lighting':False,'light_count':len(light_config),'light_configuration':light_config,
        'section_zeta':.5,'section_contours':draw_contours,'section_is_data_slice':True,'levels':levels,
        'section_triangles':int(len(faces)),'section_sampling_intervals':[n,n],
        'camera':SOLID_CAMERA,'colormap':'RdBu_r','display_range':[lo,hi],
        'colorbar_alignment':'right vertical frame edge','right_frame_edge_bbox':list(bbox),
        'body_material':{'ambient':.38,'diffuse':.70,'specular':.18,'specular_power':42},
        'frame_line_width_pixels':1.6,'colourbar_bbox':bbox})
    if visibility_window is not None:meta['display_only_visibility_window']=dict(visibility_window)
    return meta
