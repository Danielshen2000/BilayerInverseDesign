import gmsh
import numpy as np
import os
from fenics import *
import time
import sys

# testnum = int(sys.argv[1])  # test number
# h = float(sys.argv[2])  # mesh length
# T_rat = float(sys.argv[3])  # thickness ratio
testnum = 1  # test number
h = 0.02 # mesh length
T_rat = 0.05 # thickness ratio
L = 1
W = 1 * L
T = T_rat * L

Mpattern = np.ones((10,10),dtype='float')*0.001

Mpattern[5,:]=1
Mpattern[:,5]=1

DV = Mpattern.flatten()
DV_all = np.ones(np.shape(DV))
teststr = "test" + str(testnum)


def generate_mesh(filename, Mpattern, h):
    i_range = np.shape(Mpattern)[0]
    j_range = np.shape(Mpattern)[1]
    L_grid = L / i_range
    W_grid = W / j_range
    gmsh.initialize()
    ep_layer = gmsh.model.occ.addBox(0, 0, 0, L, W, T)
    ms_layer = []
    for i in range(i_range):
        for j in range(j_range):
            x0 = i * L_grid
            y0 = j * W_grid
            ms_layer.append(gmsh.model.occ.addBox(x0, y0, T, L_grid, W_grid, T))
    gmsh.model.occ.removeAllDuplicates()
    gmsh.model.occ.synchronize()
    gdim = 3
    gmsh.model.addPhysicalGroup(gdim, [ep_layer], 0)
    for i in range(i_range * j_range):
        gmsh.model.addPhysicalGroup(gdim, [ms_layer[i]], i + 1)
    gmsh.option.setNumber("Mesh.CharacteristicLengthMin", h)
    gmsh.option.setNumber("Mesh.CharacteristicLengthMax", 10 * h)
    gmsh.option.setNumber("Mesh.MshFileVersion", 2.0)
    gmsh.model.mesh.generate(gdim)
    gmsh_model_rank = 0
    gmsh.write(filename + '.msh')
    gmsh.finalize()
    return filename + '.msh'


def convert_mesh(filename):
    msh_file = filename.split('.')[0] + '.msh'
    xml_file = filename.split('.')[0] + '.xml'
    os.system('dolfin-convert ' + msh_file + ' ' + xml_file)
    return xml_file


mymsh = generate_mesh(teststr, Mpattern, h)
myxml = convert_mesh(mymsh)

mesh = Mesh(myxml)
physical_region = myxml.split('.')[0] + '_physical_region.xml'
markers = MeshFunction("size_t", mesh, physical_region)
d = mesh.topology().dim()


class MaterialConstant(UserExpression):
    def __init__(self, const1, const2, DV, markers, **kwargs):
        self.markers = markers
        self.const1 = const1
        self.const2 = const2
        self.DV = DV
        super().__init__(**kwargs)

    def eval_cell(self, value, x, ufc_cell):
        if self.markers[ufc_cell.index] == 0:
            value[0] = self.const1
        else:
            i_range = np.shape(self.DV)[0]
            for i in range(i_range):
                if self.markers[ufc_cell.index] == i + 1:
                    value[0] = self.const2 * self.DV[i]

    def value_shape(self):
        return ()

    def store_pvd(self, mesh, file_name, field_name):
        ScalarFS = FunctionSpace(mesh, 'DG', 0)
        mat_const = project(self, ScalarFS)
        file = File(file_name)
        mat_const.rename(field_name, "")
        file << mat_const


# val1 = 1
# val2 = 10
# mat_const = MaterialConstant(val1, val2, DV, markers, degree=0)
# mat_const.store_pvd(mesh, "mat_const.pvd", "MyMaterialConstant")


# setting up material constants
Em = 50
Ee = 1
E = MaterialConstant(Ee, Em, DV, markers, degree=0)
num = 0.4
nue = 0.4
nu = MaterialConstant(nue, num, DV_all, markers, degree=0)
mu = E / 2 / (1 + nu)
Lambda = E * nu / ((1+nu)*(1-2*nu))
# define growth
gm = -0.4
ge = 0
g = MaterialConstant(ge, gm, DV, markers, degree=0)

domain_markers = MeshFunction('size_t', mesh, mesh.topology().dim())
dx = Measure('dx', domain=mesh, subdomain_data=domain_markers)

# Function Space
degreeElements = 1
P1 = FiniteElement('Lagrange', mesh.ufl_cell(), degreeElements)
R = FiniteElement('Real', mesh.ufl_cell(), 0)
VFS = FunctionSpace(mesh, MixedElement([(P1 * P1 * P1), (R * R * R), (R * R * R)]))
MFS = FunctionSpace(mesh, MixedElement([((P1 * P1 * P1), (R * R * R), (R * R * R)), R]))
VFS_u = VectorFunctionSpace(mesh, 'Lagrange', degreeElements)
ScalarFS = FunctionSpace(mesh, 'DG', 0)

# define function and split it into displacements u and Lagrange multipliers
f0 = Function(VFS)
u0, c_trans0, c_rot0 = split(f0)
tf0 = TestFunction(VFS)

f = Function(MFS)
f_old = Function(MFS)
u_combined, arc = split(f)
u, c_trans, c_rot = split(u_combined)
u_combined_old, arc_old = split(f_old)
u_old, c_trans_old, c_rot_old = split(u_combined_old)

dtf = TrialFunction(MFS)

# define test function
tf = TestFunction(MFS)
tu_combined, tarc = split(tf)
tu, tc_trans, tc_rot = split(tu_combined)


def neohookean(u, g, f0=None):
    F = Identity(d) + grad(u)
    if f0 is None:
        F_g = Identity(d) * (1 + g)
    else:
        F_g = Identity(d) + g * outer(f_0, f_0)
    J_g = det(F_g)
    F_e = F * inv(F_g)
    J_e = det(F_e)
    C = F_e.T * F_e
    I_e = tr(C)
    elastic = mu / 2 * (I_e - 3 - 2 * ln(J_e)) + Lambda / 2 * ln(J_e) ** 2
    return elastic


file = File("ME_TEST{}/displacement.pvd".format(testnum));

parameters["form_compiler"]["quadrature_degree"] = 5
# Iterative Steps Configuration
first_iteration_flag = True
steps = 10  # Initial Step
g_inc = 1/steps
g_now = 0

r = Expression(('x[0]', 'x[1]', 'x[2]'), degree=1) # Undeformed coordinates
k = 1
count = 1

E_elas0 = neohookean(u0, g_inc * g)
E_ctra0 = dot(c_trans0, u0)
E_crot0 = c_rot0[0] * (r[1] * u0[2] - r[2] * u0[1]) - c_rot0[1] * (r[0] * u0[2] - r[2] * u0[0]) + c_rot0[2] * (
        r[0] * u0[1] - r[1] * u0[0])
E_total0 = E_elas0 * dx + E_ctra0 * dx + E_crot0 * dx
Res0 = derivative(E_total0, f0, tf0)

fileS = File("ME_TEST{}/displacement.pvd".format(testnum));
E_plot = project(E, ScalarFS, solver_type="cg", preconditioner_type="amg")
fileE = File("ME_TEST{}/elasticmodulus.pvd".format(testnum));
E_plot.rename("Elastic Modulus", "")
fileE << (E_plot, -g_now * gm)

n_sampling = 50  # number of sampling points on one dimension
L_samp = L / n_sampling
W_samp = W / n_sampling

tic = time.perf_counter()
while (abs(g_now - 1.0) > 1e-5 and g_now < 1.0):
    if first_iteration_flag:
        solve(Res0 == 0, f0, solver_parameters={"newton_solver":
                                                    {'linear_solver': 'mumps', "relative_tolerance": 1e-9,
                                                     "absolute_tolerance": 1e-10,
                                                     "maximum_iterations": 50}})
        Res_temp = inner((u0 + u_old), tu) * dx + inner((c_trans0 + c_trans_old), tc_trans) * dx + inner(
            (c_rot0 + c_rot_old), tc_rot) * dx + (g_inc + arc_old) * tarc * dx
        solve(Res_temp == 0, f_old, solver_parameters={"newton_solver":
                                                           {'linear_solver': 'mumps', "relative_tolerance": 1e-9,
                                                            "absolute_tolerance": 1e-10,
                                                            "maximum_iterations": 50}})
        norm_u = assemble(dot(u0, u0) * dx + dot(c_trans0, c_trans0) * dx + dot(c_rot0, c_rot0) * dx);
        # norm_u=assemble(dot(f0,f0)*dx)
        # print(norm_u)
        norm_arc = g_inc
        volume = assemble((1. * dx))
        E_elas = neohookean(u, arc * g)
        E_ctra = dot(c_trans, u)
        E_crot = c_rot[0] * (r[1] * u[2] - r[2] * u[1]) - c_rot[1] * (r[0] * u[2] - r[2] * u[0]) + c_rot[2] * (
                r[0] * u[1] - r[1] * u[0])
        E_total = E_elas * dx + E_ctra * dx + E_crot * dx
        ALE = (dot(u_combined - u_combined_old, u_combined - u_combined_old) / norm_u / k + (
                ((arc - arc_old) / norm_arc) ** 2) / volume / k - 2. / volume) * tarc * dx

        Res = derivative(E_total, u_combined, tu_combined) + ALE

        Jac = derivative(Res, f, dtf)
        first_iteration_flag = False

    temp = 2 * f.vector()[:] - f_old.vector()[:]
    f_old.vector()[:] = f.vector()[:]
    f.vector()[:] = temp
    Res = derivative(E_total, u_combined, tu_combined) + ALE

    Jac = derivative(Res, f, dtf)
    solve(Res == 0, f, J=Jac, solver_parameters={"newton_solver":
                                                     {'linear_solver': 'mumps', "relative_tolerance": 1e-9,
                                                      "absolute_tolerance": 1e-10,
                                                      "maximum_iterations": 50}})
    g_now = f.vector()[:][-1]
    print("-----------Current Arc is-----------", g_now)
    print("-----------Iteration Number is-----------", count)
    count += 1

    gradient= assemble(grad(E_total))
    # gradient = np.array(assemble(derivative(E_total, u, tu)).get_local())
    # print(derivative(E_total, u, tu))
    # hessian = np.array(assemble(derivative(derivative(E_total, u, tu), u, tu)).get_local())
    # print(gradient)
    # print(hessian)

    disp = project(u, VFS_u, solver_type="cg", preconditioner_type="amg")
    disp.rename("displacements", "")
    fileS << (disp, -g_now * gm);
    sav = open("data/data{}.txt".format(testnum), "a+")
    sav.write("{} ".format(-g_now * gm))
    for i in range(n_sampling):
        for j in range(n_sampling):
            sav.write("{} ".format(disp(i * L_samp, j * W_samp, 0)[2]))
    sav.write("\n")
    sav.close()

toc = time.perf_counter()
print("Total time is ", toc - tic)
disp = project(u, VFS_u, solver_type="cg", preconditioner_type="amg")
disp.rename("displacements", "")
fileS << (disp, -g_now * gm);
# E_plot = project(E, ScalarFS, solver_type="cg", preconditioner_type="amg")
# fileS = File("ME_TEST{}/elasticmodulus.pvd".format(testnum));
# E_plot.rename("Elastic Modulus", "")
# fileS << (E_plot, -g_now * gm)
