# RDycore YAML Input Specification

You can configure an RDycore simulation by creating a text file that uses
the [YAML](https://yaml.org/) markup language. Typically, these files have a
`.yml` or `.yaml` suffix like [`ex2b.yaml`](https://github.com/RDycore/RDycore/blob/main/driver/tests/swe_roe/ex2b.yaml).
In this section, we describe how to express the specifics for your simulation
using the YAML syntax.

Before a YAML file is parsed, RDycore performs some string substitutions to
allow certain parameters to be used, e.g. for setting the names of data files
based on different build configurations. The following table lists the patterns
that are replaced, and the substitutions that replace them.

| Pattern            | Substitution                                                           |
| ------------------ | ---------------------------------------------------------------------- |
| `${PETSC_ID_TYPE}` | `int32` or `int64` based on whether PETSc is built with 64-bit indices |

RDycore's YAML input is broken up into several sections, each responsible for a
different aspect of the desired simulation. These sections fall into several
broad categories:

* **Model equations and discretizations**
    * [physics](input.md#physics): configures the different physical models
      represented within RDycore
    * [numerics](input.md#numerics): specifies the numerical methods used
      to solve the model equations
    * [grid](input.md#grid): defines RDycore's discrete computational domain
    * [regions](input.md#regions): associates regions (disjoint sets of cells)
      defined in a grid file with human-readable names
    * [boundaries](input.md#boundaries): associates boundaries (disjoint sets of
      edges) defined in a grid file with human-readable names
    * [time](input.md#time): defines the timespan for the simulation, sets
      limits and units for time stepping
* **Simulation diagnostics, output, and restarts**
    * [logging](input.md#logging): controls informational messages logged to
      files or to the terminal
    * [output](input.md#output): configures simulation output, including
      scalable I/O formats and related parameters
    * [checkpoint](input.md#checkpoint): configures simulation checkpoint
      files, which are used for restarts
    * [restart](input.md#restart): configures whether a simulation is restarted
      from a previously saved checkpoint file
* **Material properties**
    * [materials](input.md#materials): defines the materials available to
      the simulation
    * [surface_composition](input.md#surface_composition): associates
      materials defined in the `materials` section with files in which the
      relevant material properties are stored
* **Initial and boundary conditions, source terms**
    * [initial_conditions](input.md#initial_conditions): associates initial
      conditions (as defined in `flow_conditions`, `sediment_conditions`, `salinity_conditions`,
      and/or `heat_conditions`) with specific regions defined in the `regions`
      section
    * [sources](input.md#sources): associates source contributions
      (as defined in `flow_conditions`, `sediment_conditions`, `salinity_conditions`,
      and/or `heat_conditions`) with specific regions defined in the `regions`
      section
    * [boundary_conditions](input.md#boundary_conditions): associates boundary
      conditions (as defined in `flow_conditions`, `sediment_conditions`, `salinity_conditions`,
      and/or `heat_conditions`) with specific boundaries defined in the
      `boundaries` section
    * [flow_conditions](input.md#flow_conditions): defines flow-related
      parameters that can be used to specify initial/boundary conditions and
      sources
    * [sediment_conditions](input.md#sediment_conditions): defines sediment-related
      parameters that can be used to specify initial/boundary conditions and
      sources
    * [salinity_conditions](input.md#salinity_conditions): defines salinity-related
      parameters that can be used to specify initial/boundary conditions and
      sources
    * [heat_conditions](input.md#heat_conditions): defines heat-related
      parameters that can be used to specify initial/boundary conditions and
      sources
* **Running Ensembles**
    * [ensemble](input.md#ensemble): defines sets of parameters that vary
      between ensemble members so RDycore can run several simulations at once

Each of these sections is described below, with a motivating example.

## `boundaries`

```yaml
boundaries:
  - name: top_wall
    grid_boundary_id: 2
  - name: bottom_wall
    grid_boundary_id: 3
  - name: exterior
    grid_boundary_id: 1
```

The `boundaries` section is a sequence (list) of boundary definitions, each of
which contains the following parameters:

* `name`: a human-readable name for the boundary
* `grid_boundary_id`: an integer identifier associated with a disjoint set of
  grid edges. If this identifier is not found within the grid file specified
  in the `grid` section, a fatal error occurs.

Boundary definitions can appear in any order within the sequence. The
`boundaries` section is optional, and need not be specified if you don't need to
associate a specific boundary condition with a specific boundary.

## `boundary_conditions`

```yaml
boundary_conditions:
  - boundaries: [top_wall]
    flow: reflecting_bc
  - boundaries: [bottom_wall]
    flow: outflow_bc
```

The `boundary_conditions` section is a sequence (list) associating `flow`,
`sediment`, and `salinity` conditions (as defined in their respective sections)
with boundaries (as defined in the `boundaries` section). A boundary can have
at most one set of boundary conditions associated with it, but a boundary
condition can be associated with multiple boundaries, as indicated by the
`boundaries` field, which accepts a list of boundary names. If no boundary
conditions are given for a specific boundary, that boundary is assigned an
automatically-generated reflecting boundary condition and homogeneous Neumann
sediment and salinity conditions.

The above example shows a valid configuration for a simulation in which sediments
and salinity are not modeled, so only the `flow` parameter is required. The
presence of sediment boundary concentrations requires the `sediment` parameter,
as the presence of salinity concentrations requires the `salinity` parameter.

Like the `boundaries` section, the `boundary_conditions` section is optional.
If no boundary conditions are specified, all boundaries are assumed to have a
reflecting boundary condition.

## `checkpoint`

```yaml
checkpoint:
  format: hdf5
  interval: 100
```

The `checkpoint` section contains fields that specify whether and how RDycore
writes checkpoint files, which can be used to restart simulations using
parameters in the `restart` section.

* `format`: the format of the checkpoint files to be written. This can be either
  `binary` (the default) or `hdf5`.
* `interval`: the number of time steps taken between writing checkpoint files.
  This must be a positive integer.
* `prefix`: an optional prefix for checkpoint files. If omitted, the prefix for
  checkpoint files is the prefix of the YAML input file name for the simulation.

The name of a checkpoint file written at time step `N` is `<prefix>.rdycore.r.<N>.<format>`,
where `<prefix>` is the checkpoint prefix and `<format>` is `bin` for a binary
file and `h5` for an HDF5 file.

This section is optional. If omitted, no checkpoint files are written.

## `ensemble`

```yaml
ensemble:
  size: 3
  members:
  - name: member0
    materials:
    - name: smooth
      properties:
        manning:
          value: 0.15
  - name: member1
    materials:
    - name: smooth
      properties:
        manning:
          value: 0.20
  - name: member2
    materials:
    - name: smooth
      properties:
        manning:
          value: 0.25
    flow_conditions:
    - name: domain_flow_ic
      type: dirichlet
      file: Differnt.Houston1km.ic.${PETSC_ID_TYPE}.bin
      format: binary
```

The `ensemble` section defines parameter sets used to construct an ensemble
of simulations with different parameters.

Currently, this section lists all ensemble members, each with
specific parameters overridden. This explicit approach to constructing ensembles
allows the parameter sampling procedure to be performed by external tools.
Here are the fields of the `ensemble` section:

* `size`: the number of ensemble members. This parameter is redundant in the
  sense that the number of ensemble members can be determined by the `members`
  field (below), but RDycore throws an error if the actual number of members
  does not match this parameter.
* `members`: a list of ensemble members, specified using YAML's sequence syntax
  (`-`). An ensemble member is just a collection of sections containing
  overridden parameters. An optional `name` field provides a name for each
  ensemble member; if omitted, the ensemble is automatically named in
  relation to its index within the list of members.

Use the syntax (`-`) to add a member to the ensemble's `members` field. The
member consists of a set of sections with specific overridden parameters.
Sections that can be overridden in an ensemble member are:

* [`grid`](input.md#grid)
* [`materials`](input.md#materials)
* [`flow_conditions`](input.md#flow_conditions)
* [`sediment_conditions`](input.md#sediment_conditions)
* [`salinity_conditions`](input.md#salinity_conditions)
* [`heat_conditions`](input.md#heat_conditions)

The example above redefines the Manning coefficient of the `smooth`
[material](input.md#materials) defined elsewhere in the file. In plain language,
the example varies the smoothness of the `smooth` material between ensemble
members. Additionally, the file used to initialize the `domain_flow_ic`
condition is overridden for the third member (`member2`).

This syntax is a bit cumbersome for assembling ensembles by hand, but it's a
simple mechanism for overriding parameters within ensemble members without
creating any new syntax for simulation input.

## `flow_conditions`

```yaml
flow_conditions:
  - name: dam_top_ic
    type: dirichlet
    height: 10
    x_momentum: 0
    y_momentum: 0
  - name: dam_bottom_ic
    type: dirichlet
    file: dam_ics.dat
    format: binary
  - name: reflecting_bc
    type: reflecting
  - name: outflow_bc
    type: critical-outflow
```

The `flow_conditions` section contains a sequence of sets of parameters defining
flow within a cell or cell boundary (edge). These flow conditions can be used
to define initial conditions, source contributions, and boundary conditions
elsewhere in the file. The parameters that define a flow condition are

* `name`: a human-readable name that can be used to refer to this flow condition
* `type`: the type of constraint applied by this flow condition. Available
  options are
    * `dirichlet`: the condition explicitly specifies the value of relevant
      flow variables. This is useful for Dirichlet boundary conditions,
      initial conditions, and source terms.
    * `neumann`: the condition explicitly specifies the value of the directional
      derivative of relevant flow variables on cell boundaries. This is useful
      only for boundary conditions. Currently, only homogeneous Neumann conditions
      are supported.
    * `reflecting`: the condition specifies that no flow occurs through a given
      boundary, and that the boundary reflects the momentum contained in the flow.
      Useful only for boundary conditions.
    * `critical-outflow`: the condition specifies that flow through a boundary
      is defined by a critical outflow condition. Useful only for boundary
      conditions.

In the case of a Dirichlet condition, flow is prescribed by providing parameters
to set the water height and momentum. This can be done in one of two ways:

1. By specifying the parameters directly using the following fields:

    * `height`: the height of water [m] at the relevant point (within a cell
      or on its boundary)
    * `x_momentum`: the `x` component of the momentum [kg m/s] at the relevant
      point (within a cell or on its boundary)
    * `y_momentum`: the `y` component of the momentum [kg m/s] at the relevant
      point (within a cell or on its boundary)

2. By specifying a file from which data for these parameters is to be read. The
   data is read into the components of the solution vector that correspond
   to the cells belonging to the region to which this flow condition is
   assigned:

   * `file`: the path for the file from which data is read, specified relative
     to the directory in which the RDycore executable was run.
   * `format`: the format of the data in the file, which current must be
     `binary` (specifying PETSc's binary format).

## `grid`

```yaml
grid:
  file: breaking-dam.exo
```

The `grid` section defines the computational domain used by RDycore. Currently,
has only a single parameter:

* `file`: the file containing the grid representing the computational domain.
  This grid must be stored in a format supported by PETSc's [DMPlex](https://petsc.org/release/manual/dmplex/)
  data structure.

## `initial_conditions`

```yaml
initial_conditions:
  - region: upstream
    flow: dam_top_ic
  - region: downstream
    flow: dam_bottom_ic
```

The `initial_conditions` section is a sequence (list) associating `flow`,
`sediment`, `salinity`, and `temperature` conditions (as defined in their respective sections)
with regions (as defined in the `regions` section). A region must have exactly
one set of initial conditions associated with it. The above example shows a valid
configuration for a simulation in which sediments and salinity are not modeled,
so only the `flow` parameter is required. The presence of sediment concentrations
requires the `sediment` parameter, just as a salinity concentration or temperature require a
`salinity` and `temperature` parameter.

## `logging`

```yaml
logging:
  file: rdycore.log
  level: info
```

The `logging` section controls how messages emitted by RDycore are logged.
The relevant parameters in this section are

* `file`: the file to which logged messages are written, relative to the
  directory in which RDycore (coupled or uncoupled) is executed. If this
  parameter is omitted, logged messages are written to standard output.
* `level`: the desired level of detail that determines which messages are
  logged. Available options are
    * `none`: no messages are logged
    * `warning`: only warnings/urgent messages are logged
    * `info`: warnings and informational messages are logged
    * `detail`: warnings, informational messages, and messages with some
      degree of technical detail are logged
    * `debug`: all messages including debugging prints are logged

## `materials`

```yaml
materials:
  - name: smooth
    properties:
      manning:
        value: 0.15
  - name: rough
    properties:
      manning:
        file: rough-manning.dat
        format: binary
```

The `materials` section is a sequence (list) of named materials defined by
specific material properties. Each material is essentially a named list of
material properties specified either directly by value or by data in a specific
file with a specific format. A material itself is specified by the following
fields:

* `name`: a human-readable name that can be used to refer to a material
* `properties`: a mapping of material properties, with property names
  mapped to one or more of the following fields:
    * `value`: the value of the material property (omitted when `file` is specified)
    * `file`: the name of a file from which the property is to be read (omitted when `value` is specified)
    * `format`: the format of the specified file (if any)

Valid material properties are:

* `manning` (required): the value of the [Manning roughness coefficient](https://en.wikipedia.org/wiki/Manning_formula)
  for the material

## `numerics`

```yaml
numerics:
  spatial: fv
  temporal: euler
  riemann: roe
```

The `numerics` section defines the spatial and temporal discretizations used by
RDycore. The parameters that define these discretizations are

* `spatial`: determines the spatial discretization. Can be either `fv` for
  a finite volume method, or `fe` for a finite element method. Currently, only
  `fv` is implemented. Default value: `fv`
* `temporal`: determines the method of time integration used. Can be `euler`
  for the forward Euler method, `rk4` for a 4th-order Runge-Kutta method, or
  `beuler` for the L-stable backward Euler method. Currently, only `euler` and
  `rk4` are supported. Default value: `euler`
* `riemann`: determines the form of the Riemann solver used for the shallow
  water equations. Can be `roe` for the Roe solver or `hllc` for the HLLC solver.
  Currently, only `roe` is implemented. Default value: `roe`

## `output`

```yaml
output:
  directory: output
  fields:
    - Height
    - MomentumX
    - MomentumY
    - WaterSource
  format: xdmf
  output_interval: 100
  batch_size: 1
  time_series:
    boundary_fluxes: 10
    time_steps: true
    observations:
      interval: 10
      sites:
        cells: [0, 1, 2, 3, 4, 5, 6]
      time_sampling:
        instantaneous: true
```

The `output` section controls simulation output, including visualization and
time series data (**but excluding checkpoint data**). Relevant parameters are

* `directory`: the name of the directory to which output is written. It can be
  a relative or absolute path, and is created if it doesn't already exist.
  Default value: `output`
* `fields`: a list of fields to include in each output file, expressed in YAML
  array syntax (typically with hyphenated items on separate lines). This item is
  optional, and if omitted the selected fields are the components of the
  solution (e.g. `Height`, `MomentumX`, `MomentumY` for the shallow water
  equations). **NOTE: This feature works only for XDMF output!** Available
  options are
    * `Height`: water height $h$
    * `MomentumX`: $x$ momentum $hu$
    * `MomentumY`: $y$ velocity $hv$
    * `ConcentrationI`: the concentration for sediment class $I$ (0, 1, 2, ...)
    * `WaterSource`: the value of the source term for $h$
    * `MomentumXSource`: the value of the source term for $hu$
    * `MomentumYSource`: the value of the source term for $hv$
    * `ConcentrationISource`: the value of the source term for sediment class $I$
* `format`: the format of the output written. Available options are
    * `none`: no output is written. This is the default value.
    * `binary`: output is written using PETSc's binary data format
    * `xdmf`: output is written in the [XDMF](https://xdmf.org/index.php/XDMF_Model_and_Format) format
    * `cgns`: output is written in the [CFD General Notation System (CGNS)](https://cgns.github.io/) format
* `output_interval`: the number of time steps between output dumps. Default value: 0 (no output)
* `time_interval`: the temporal frequency between output dumps. The is an integer with a minimum value of 1 second. Default value: 0 (no output)
* `time_unit`: units of temporal frequency output.
* `batch_size`: the number of time steps for which output data is stored in a
  single file. For example, a batch size of 10 specifies that each individual
  output file stores data for 10 time steps. Default value: 1
* `time_series`: this subsection controls time series simulation output, which
  is useful for inspection and possibly even coupling. Parameters:
    * `boundary_fluxes`: the interval (number of timesteps) at which boundary
      flux data is appended to a tab-delimited text file
    * `time_steps`: if `true`, the time step history is written to
      `<directory>/<prefix>-time_steps.dat`, one line per step attempt: step number,
      start time and step size (seconds), status (`accepted`, `rejected` or `nonfinite`),
      the edge and per-cell Courant numbers of the step, the step size proposed next, and
      the constraint that set it (`edge`, `cell`, `dry`, or `fixed` without per-step
      control). The command-line option `-time_step_history` turns it on as well. Only
      process 0 writes the file; a restart appends to it. It is available with
      `time.adaptive` and for fixed-step `euler` runs, where it does not change the
      solution.
    * `observations`: allows the specification of **observation sites**--points in space at which
      the components of the solution vector are sampled and possibly averaged. When using the
      RDycore driver, observations are written to a tab-delimited text file. Parameters include:
        * `interval`: the number of steps between recorded observations
        * `sites`: the mechanism by which observation sites are specified. There are two ways to
          specify observation sites:
            * `cells`: accepts a list of **natural cell IDs** within the mesh, defining an
              observation site at the center of each given cell.
            * `file`: accepts a text file specifying **natural cell IDs** in the line-oriented
              format described below.
        * `sampling`: the method by which each component is sampled at each observation site.
            * `instantaneous` (`false` by default) can be set to `true` to sample instantaneous
              values at each site.
            * Time averaging is not yet supported, but we plan to add an `averaged` parameter in
              the future.

When specifying observation sites in a text file, use the following format:

```
number_of_observation_cells
<natural_cell_id_0>
<natural_cell_id_1>
<natural_cell_id_2>
...
<natural_cell_id_N>
```

## `physics`

```yaml
physics:
  flow:
    mode: swe
    tiny_h: 1e-7
    h_anuga_regular: 1.e-3
    source:
      method: implicit_xq2018
      xq2018_threshold: 1e-10
  sediment:
    num_classes: 1
  salinity: false
```

The `physics` section determines which model physics are active in RDycore.
There are three available physical models.

First is the flow model, which is configured in the `flow` subsection. This
model determines how flooding is represented within RDycore. The relevant
parameters in this subsection are:

* `mode`, which determines how the height of floodwater is computed. Valid
   parameters are `swe` ([shallow water equations](https://en.wikipedia.org/wiki/Shallow_water_equations))
   and `diffusive` ([diffusive wave approximation](https://en.wikipedia.org/wiki/Shallow_water_equations#Diffusive_wave),
   not yet supported). This parameter is required and has no default value.
* `tiny_h`, which is the water height below which a given point is assumed to
  be dry. Default value: `1e-7`
* `h_anuga_regular`: is the water height used in velocity regularization using the
  approach implemented in the ANUGA hydrodynamic model. e.g., the velocity in x-dir from the
  momentum in x-dir is computed as `u = (hu) * h / (h^2 + h_anuga_regular^2)`. The
  default value is `0.0`.
* `well_balancing`: the treatment of the bed-slope source term. Options are
    * `none`: the bed slope is a cell source term (default value)
    * `bradford_sanders_2002`: the well-balancing method of Bradford and Sanders
      (2002), using water surface elevations at vertices (CEED backend, no
      sediment)
    * `hydrostatic_reconstruction`: hydrostatic reconstruction of the states on
      either side of each edge, with the bed slope moved into the edge fluxes
    * `augmented_roe`: an augmented Roe solver (as in SERGHEI) whose edge
      fluctuations include the bed-slope source; see the
      [theory guide](../theory/augmented_roe.md). Currently first order only,
      without tracers (sediment, salinity, heat), and with `riemann: roe` and a
      temporal method other than ARK-IMEX.

  `hydrostatic_reconstruction` and `augmented_roe` preserve a lake at rest
  exactly, including at stationary shorelines, on any mesh.
* `source`: this subsection controls parameters governing how the flow source
  term is integrated in time. Parameters are:
  * `method`: the method for integrating the flow source term. Options are
    * `semi_implicit`: a semi-implicit source treatment (default value)
    * `implicit_xq2018`: a fully implicit source treatment based on Xilin and Qiuhua (2018)
  * `xq2018_threshold`: threshold for the implicit integration of the source
    (valid only for the `implicit_xq2018` method; default value: `1e-10`)

The second physical model is the sediment dynamics model, which evolves the
concentrations of distinct size classes of sediments. You can set the number of
size classes with the `num_classes` parameter (default value: `0`). Disable
sediment dynamics by setting `num_classes` to `0`.

The third physical model is the salinity model, which you can also enable or
disable this by setting the `salinity` parameter to `true` or `false`.

## `regions`

```yaml
regions:
  - name: upstream
    grid_region_id: 2
  - name: downstream
    grid_region_id: 1
```

The `regions` section is a sequence (list) of regions definitions, each of
which contains the following parameters:

* `name`: a human-readable name for the boundary
* `grid_region_id`: an integer identifier associated with a disjoint set of
  grid cells. If this identifier is not found within the grid file specified
  in the `grid` section, a fatal error occurs.

Region definitions can appear in any order within the sequence.

## `restart`

```yaml
restart:
  file: checkpoint-100.h5
  reinitialize: true
```

The `restart` section allows a user to specify a checkpoint file from which a
simulation is restarted.

* `file`: the name of the checkpoint file from which to restart the simulation
* `reinitialize`: a flag indicating whether to reinitialize the simulation time
  to 0 (`true`) or continue from the time at which the checkpoint file was
  written (`false`)

## `salinity_conditions`

```yaml
salinity_conditions:
  - name: my-sal-condition
    type: dirichlet
    S: 1
```

The `salinity_conditions` section contains a sequence of sets of parameters
defining the salinity concentration within a cell or cell boundary (edge).
A salinity condition can be used to define initial conditions, source
contributions, and boundary conditions elsewhere in the file. The parameters
that define a salinity condition are

* `name`: a human-readable name that can be used to refer to the salinity condition
* `type`: the type of constraint applied by this salinity condition. Available
  options are
    * `dirichlet`: the condition explicitly specifies the value of the
      salinity concentration. This is useful for Dirichlet boundary conditions,
      initial conditions, and source terms.
    * `neumann`: the condition explicitly specifies the value of the directional
      derivative of the concentration on cell boundaries. This is useful
      only for boundary conditions. Currently, only homogeneous Neumann conditions
      are supported.

In the case of a Dirichlet condition, a salinity concentration is prescribed by
providing one or more parameters. This can be done in one of two ways:

1. By specifying the concentration directly using the `concentration` parameter

2. By specifying a file from which concentration data is to be read. The
   data is read into the components of the solution vector that correspond
   to the cells belonging to the region to which this condition is assigned:

   * `file`: the path for the file from which data is read, specified relative
     to the directory in which the RDycore executable was run.
   * `format`: the format of the data in the file, which current must be
     `binary` (specifying PETSc's binary format).

## `sediment_conditions`

```yaml
sediment_conditions:
  - name: my-sed-condition
    type: dirichlet
    c0:
      value: 1
    c1:
      file: sediment-class-1.bin
      format: binary
```

The `sediment_conditions` section contains a sequence of sets of parameters
defining the sediment concentration within a cell or cell boundary (edge).
A sediment condition can be used to define initial conditions, source
contributions, and boundary conditions elsewhere in the file. The parameters
that define a sediment condition are

* `name`: a human-readable name that can be used to refer to the sediment condition
* `type`: the type of constraint applied by this sediment condition. Available
  options are
    * `dirichlet`: the condition explicitly specifies the value of the
      sediment concentration. This is useful for Dirichlet boundary conditions,
      initial conditions, and source terms.
    * `neumann`: the condition explicitly specifies the value of the directional
      derivative of the sediment concentration on cell boundaries. This is
      useful only for boundary conditions. Currently, only homogeneous Neumann
      conditions are supported.

Information for the `N` size classes is provided by specifying mappings `c0`, `c1`, ..., `cN`.
In the case of a Dirichlet condition, a sediment concentration is prescribed for each size class by
providing one or more parameters. This can be done in one of two ways:

1. By specifying the concentration directly using the `value` parameter

2. By specifying a file from which concentration data is to be read. The
   data is read into the components of the solution vector that correspond
   to the cells belonging to the region to which this flow condition is
   assigned:

   * `file`: the path for the file from which data is read, specified relative
     to the directory in which the RDycore executable was run.
   * `format`: the format of the data in the file, which current must be
     `binary` (specifying PETSc's binary format).

All size classes must be specified for each Dirichlet condition.

## `sources`

```yaml
sources:
  - region: upstream
    flow: dam_top_src
  - region: downstream
    flow: dam_bottom_src
```

The `sources` section is a sequence (list) associating `flow`, `sediment`, and
`salinity` sources (as defined in their respective sections) with regions (as
defined in the `regions` section). Sources are optional for each region--if
omitted, a region has no source contributions. A region may have no more than
one set of source conditions associated with it. The above example shows a valid
configuration for a simulation in which sediments and salinity are not modeled,
so only the `flow` parameter is required. The presence of sediment sources
requires the `sediment` parameter, as the presence of salinity sources requires
the `salinity` parameter.

## `surface_composition`

```yaml
surface_composition:
  - region: upstream
    material: smooth
  - region: downstream
    material: rough
```

The `surface_composition` section is a sequence (list) associating materials
(as defined in the `materials` section) with regions (as defined in the
`regions` section). Since regions and materials both have human-readable names,
the association between the two is made clear by the `region` and `material`
parameters in each entry. A region is understood to be completely filled with
the material with which it is associated--the relationship between regions and
materials is necessarily 1:1.

## `heat_conditions`

```yaml
heat_conditions:
  - name: placeholder_heat_ic
    type: dirichlet
    water_temperature: 0.0        # water surface temperature (°C)
  - name: placeholder_heat_source
    type: dirichlet
    water_temperature: 0.0        # water surface temperature (°C)
    downwelling_shortwave: 0.0    # downwelling shortwave radiation (W/m²)
    downwelling_longwave: 0.0     # downwelling longwave radiation (W/m²)
    wind_speed: 0.0               # wind speed (m/s)
    air_temperature: 0.0          # air temperature (°C)
```

The `heat_conditions` section defines named heat conditions that can be
referenced from `initial_conditions`, `sources`, and `boundary_conditions`.
Each entry has the following fields:

* `name`: a unique name identifying this condition
* `type`: the condition type (e.g., `dirichlet`)
* `water_temperature`: water surface temperature (°C). Required for initial conditions.
* `downwelling_shortwave`: downwelling shortwave radiation flux (W/m²). Used for source conditions.
* `downwelling_longwave`: downwelling longwave radiation flux (W/m²). Used for source conditions.
* `wind_speed`: wind speed (m/s). Used for source conditions.
* `air_temperature`: air temperature (°C). Used for source conditions.

All sub-fields except `water_temperature` are optional and primarily meaningful
for source conditions providing atmospheric forcing.

## `time`

```yaml
time:
  date: 2025-02-01-11:10:02
  stop: 1
  unit: years
  stop_n: 1000
  coupling_interval: 0.01
```

The `time` section determines the time-stepping strategy used by RDycore using
the following parameters:

* `date`: a timestamp in the format `YYYY-MM-DD-hh:mm:ss` OR `YYYY-MM-DD`, where
    * `YYYY` is a 4-digit year
    * `MM` is a 2-digit month index
    * `DD` is a 2-digit calendar day
    * `hh` is a 2-digit hour (00-23, 00 if omitted)
    * `mm` is a 2-digit minute (00-59, 00 if omitted)
    * `ss` is a 2-digit second (00-59, 00 if omitted)
* `stop`: the length of time after which the simulation stops (expressed in `unit`)
* `unit`: the unit of measure in which `duration` is expressed. Available
  options are `seconds`, `minutes`, `hours`, `days`, `months`, and `years`.
  This parameter is required if `stop` is used.
* `stop_n`: the number of steps after which the simulation ends
* `time_step`: a fixed size used for the time step in the desired units.
* `coupling_inverval`: the time interval (expressed in `unit`) at which
  RDycore advances without coupling to E3SM. By default, RDycore runs a single
  time step without coupling to E3SM.

The `unit` parameter is required. If the `date` parameter is given, output filenames
are timestamped relative to the start date; otherwise, they are indexed by time step.

If fixed timesteps are desired, exactly two of `stop`, `stop_n`, and `time_step`
must be specified. The third of these parameters is then computed from the two given.

RDycore supports adaptive timestepping, in which the time step is increased or
decreased as necessary to meet a target Courant number. This behavior is enabled with
the `adaptive` subsection within the `time` section:

```yaml
time:
  date              : 2025-02-01-11:10:02
  stop              : 0.005
  coupling_interval : 0.001
  unit              : hours
  adaptive:
    enable                 : true     # false or true. The values below are only used if is enable=true
    method                 : step     # step (per-step CFL control) or interval (default)
    target_courant_number  : 0.9      # limit on the edge Courant number
    max_cell_courant_number: 0.8      # limit on the per-cell Courant number (optional, default 0.8)
    max_increase_factor    : 2        # At max, the dt can be doubled from one step to the next
    initial_time_step      : 0.00001  # initial timestep
```

Two Courant numbers limit the time step $\Delta t$:

* the edge Courant number $a_{max} L \Delta t / \min(A_L, A_R)$, limited by
  `target_courant_number`, where $a_{max}$ is the edge's maximum wave speed, $L$ its
  length, and $A_L$, $A_R$ the areas of the cells on either side;
* the per-cell Courant number $\Delta t \sum_e a_{max,e} L_e / A$, summed over the edges of
  a cell of area $A$, limited by `max_cell_courant_number` (default 0.8). It can also be set
  on the command line with `-max_cell_courant_number <value>`, which overrides the YAML
  value, and must lie in (0, 1].

A cell's forward Euler update adds the fluxes of all its edges, so the per-cell Courant
number is the one that governs stability: keeping it at or below 1 keeps water heights
non-negative. It is up to three times the edge Courant number on triangles. Both are
maxima over all edges or cells and over the right-hand-side evaluations of a step. The
allowed step is the smaller of `target_courant_number` and `max_cell_courant_number` times
the corresponding CFL time step (the step size at which that Courant number is 1).

Two methods are available:

* `step`: the time step is chosen every step. A step longer than the allowed step is
  rejected and repeated with a shorter one, and the next step is `safety` times the allowed
  step, limited to `max_increase_factor` times the previous step. The safety factor is 0.95
  by default (`-ts_adapt_safety`). Forward Euler is run as the equivalent one-stage
  Runge-Kutta method (`TSRK` `1fe`), which can repeat a rejected step. Neither Courant
  number exceeds its limit.
* `interval`: the time step is chosen once per coupling interval, from the smallest CFL
  time steps of the previous interval, and the interval is divided into equal steps. The
  time step cannot react to a speed-up within an interval, so the Courant numbers can
  exceed their limits; the first interval runs at `initial_time_step`. Without a time step history, each process keeps a running
  maximum of its per-cell Courant numbers on the device and the processes combine them once per
  coupling interval, so this method adds no synchronization or communication to each step; the
  combined value bounds the per-cell Courant number from above. Prefer `step` for
  rapidly changing flows.

The coupling interval is always ended exactly, by shortening the last step if needed.
Rainfall and boundary conditions are held fixed within a coupling interval as for fixed
time steps, and time-averaged output and boundary flux time series are weighted by the
length of each step. A run stops with an error if the solution becomes non-finite. The solution is checked every 100 steps
(`-nonfinite_check_interval <n>`; each check synchronizes with the GPU) and at the end of every coupling
interval, since a non-finite solution cannot be recovered by rejecting a step. When
`target_courant_number` is at least `max_cell_courant_number`, the edge limit cannot bind (an edge's
Courant number never exceeds the per-cell Courant number of its smaller neighbor), so the edge Courant
number is not computed unless the time step history or `-adaptive_check_courant` reports it. With
`-adaptive_check_courant <factor>`, a run stops with an error if a coupling interval's
maximum edge or per-cell Courant number exceeds `factor` times its limit.

When time step adaptive is enabled (via `enable: true`), the `max_step` and `time_step`
entries within the `time` block cannot be specified. Instead, one need to specify an
initial time step (`initial_time_step`) in the `adaptive` sub-block. Adaptive time
stepping requires an explicit temporal scheme (`euler` or `rk4`).
