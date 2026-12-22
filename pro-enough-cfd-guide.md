# The "Pro Enough" Guide to Computational Fluid Dynamics

**By Sam Posten, ProEnough LLC** · [proenough.com](https://proenough.com) · Edition 1.0 (December 2026) · Free under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)

Welcome! You've seen the pictures: a race car wrapped in rainbow ribbons, smoke curling off a wing, blood swirling through an artery. Computational fluid dynamics (CFD) is the craft behind them: chop space and time into small pieces and let a computer grind out what the fluid does.

CFD also has a reputation: half black magic, half expensive software. The core of a flow solver fits on two pages of Python, and you're going to write one. The hard part isn't getting an answer, because modern CFD tools will *always* give you a colorful answer. The hard part is knowing whether to believe it.

So here's what **pro enough** means in this guide. You can read the Navier–Stokes equations and say what each term does. You know why simulations blow up and what to change when they do. You can pick a mesh, a turbulence model and boundary conditions for sensible reasons. And you never show anyone a flow picture without knowing how wrong it might be.

Part 1 covers fluids and their equations, and Part 2 turns them into arithmetic. In Part 3 you follow Priya as she writes a solver, tests it against a famous benchmark and sheds vortices off a cylinder. Part 4 adds real-world ingredients, and Part 5 the professional habits. You'll need calculus with partial derivatives *(The "Pro Enough" Guide to Calculus covers it)*.

*Last updated: December 2026. Software versions, student licenses, GPU support and machine learning move fast, so double-check those.*

---

## Part 1: Fluids and the Equations That Run Them

<style>p:has(> img) { break-after: avoid; page-break-after: avoid; }</style>

### 1. What CFD Is (And the 90-Second History Lesson)

#### Why You'd Simulate a Fluid
A fluid is anything that flows: air, water, honey, blood, molten steel. We care because fluids push on things (drag, lift, wind loads), carry things (heat, smoke, oxygen, pollution) and make things work (engines, pumps, hearts, weather).

There are three ways to find out what a fluid will do:

| Approach | What it gives you | The catch |
| :--- | :--- | :--- |
| **Theory** | Exact formulas and deep understanding | Only a handful of simple flows have exact solutions |
| **Experiment** | Reality, including the physics you forgot | Costs money and time; you only see where you put a sensor |
| **CFD** | Every quantity, everywhere, before anything is built | It answers the problem you *typed in*, which may not be the one you have |

CFD hasn't replaced the other two. It sits between them. Theory tells you whether the simulation is sane, experiments tell you whether it's true, and CFD lets you try thirty shapes before you cut metal for one.

People use it to shape aircraft and cars, cool phones and data centers, ventilate operating rooms, forecast weather, design turbines, study aneurysms, and make movie water look wet. (The movie version is a cousin with different priorities. It has to look right, not be right.)

#### What CFD Actually Does
Strip away the software and every CFD run is the same five moves:

```mermaid
flowchart LR
  A["Choose physics"] --> B["Build mesh"]
  B --> C["Discretize"]
  C --> D["Solve"]
  D --> E["Check"]
  E -->|"again"| A
```

Pick which equations and simplifications to use, cut space into cells, turn calculus into algebra, solve the algebra, and check the result before admiring it. Notice the arrow going back. Nobody gets it right on the first lap.

#### The 90-Second Origin Story
1. **1822–1845, the equations.** Claude-Louis Navier, then others, then George Gabriel Stokes worked out how a viscous fluid moves. The equations have barely changed since. Solving them has been the problem ever since.
2. **1922, the first CFD run, by hand.** Lewis Fry Richardson published *Weather Prediction by Numerical Process*, including a hand-computed forecast done partly while he served with an ambulance unit in the First World War. It was spectacularly wrong. He also imagined a great hall of human computers calculating the world's weather in step, which is a fair description of a modern compute cluster.
3. **1928, the speed limit.** Richard Courant, Kurt Friedrichs and Hans Lewy showed that a numerical scheme can't work if its time step lets the physics outrun the grid. You'll meet their CFL condition many times.
4. **Late 1950s and 60s, Los Alamos.** Francis Harlow's group developed much of the toolkit for computing fluid motion on early machines, including the marker-and-cell method of 1965, whose staggered grid we'll use in Part 3.
5. **1967–1972, incompressible flow gets practical.** Alexandre Chorin introduced the projection method, and Suhas Patankar and Brian Spalding published SIMPLE. Descendants of both run inside today's codes.
6. **The 1970s to 90s, turbulence models and commercial codes.** Two-equation models made turbulent flow affordable, and CFD became something you could buy.
7. **2004, open source.** OpenFOAM was released for free, and a serious general-purpose code became available to anyone with a computer and patience.
8. **Today.** Graphics processors do the heavy lifting, and machine-learned models promise instant answers. Section 36 sorts the real from the hype.

#### What CFD Is Not
It isn't a virtual wind tunnel, despite the brochures. A wind tunnel contains real air, which solves the full equations for free and never forgets a term. A simulation contains only what you put in. If you didn't model the rough surface, the gap or the gust, they don't exist.

> [!IMPORTANT]
> **Learning CFD isn't a license to certify things.** Anything where a wrong answer can hurt someone, such as aircraft, pressure systems, medical devices, structures or smoke control, needs qualified engineers, applicable codes and physical testing. This guide teaches you to understand and question simulations, not to sign them off.

> **Try It Yourself (5 mins):** Pick one object near you that a fluid acts on: a fan, a mug of coffee, a bike helmet. Write down (1) one number you'd want to know about the flow, (2) one way to measure it, and (3) one thing a simulation might leave out. Keep the note. You'll be able to answer it properly by Part 5.

---

### 2. Setting Up Your CFD Lab

You need far less than you think. Everything in Parts 2 and 3 runs on an ordinary laptop with Python and two libraries.

| Tool | Job | Cost |
| :--- | :--- | :--- |
| **Python 3** with **NumPy** and **SciPy** | Every solver in this guide | Free |
| **matplotlib** | Plots | Free |
| **uv** | Runs scripts with the right libraries, no setup | Free |
| **ParaView** | Looking at 3D results later on | Free, open source |
| **OpenFOAM** | A real, general CFD code (Section 24) | Free, open source |

The scripts live in the `code/` folder of [this guide's repository](https://github.com/sposten/CFDPE). With [uv](https://docs.astral.sh/uv/) installed, this runs one with its libraries and leaves nothing behind:

```bash
cd code
uv run --no-project --with numpy --with scipy python cavity.py 64 100
```

That solves the famous "lid-driven cavity" at a Reynolds number of 100 on a 64 × 64 grid. Here's the real output from the laptop this guide was written on:

```text
Re=100  grid=64x64  steps=5600  dt=4.88e-03
max |div u|      = 1.6e-14
psi min          = -0.103180 at x=0.6094, y=0.7344
min u, centerline= -0.21279
wall-clock       = 1.0 s
```

One second for a Navier–Stokes solution. By Section 21 you'll know what every line means, and how many of those digits you can trust.

If you'd rather use plain `pip`:

```bash
python3 -m venv cfd
source cfd/bin/activate          # Windows PowerShell: cfd\Scripts\Activate.ps1
pip install numpy scipy matplotlib
```

> [!NOTE]
> **Why Python, when "real" CFD codes are C++ or Fortran?** Because NumPy hands whole-array operations to compiled code, so our 2D solvers are quick enough, and you can read them. Once a problem has millions of cells and needs many machines, you want a compiled, parallel code. The ideas are identical.

> **Try It Yourself (5 mins):** Run the command above, then run it again with `python cavity.py 32 100`. How do `min u` and the run time change? Write both values of `min u` down. You've just started a grid-convergence study.

---

### 3. A Fluids Refresher: Sticky, Swirly and Squashy

You can go a long way in CFD with four ideas: viscosity, the no-slip wall, laminar versus turbulent, and compressibility.

#### Viscosity: Internal Friction
Slide a deck of cards. Each card drags the next. In a fluid, neighboring layers moving at different speeds drag on one another the same way, and **viscosity** measures how strongly. For everyday fluids like air and water, the shear stress is proportional to how fast velocity changes across the layers:

$$
\tau = \mu \frac{\partial u}{\partial y}
$$

Here $\tau$ (tau) is force per area, $\mu$ (mu) is the **dynamic viscosity**, and $\partial u/\partial y$ is the velocity gradient. Fluids that obey this are **Newtonian**. Ketchup, paint and blood don't quite, and they need a fancier law.

Divide by density and you get the **kinematic viscosity**, $\nu = \mu/\rho$ (nu), in m²/s. It's how quickly *momentum diffuses* through the fluid. Two numbers worth remembering, both near 20 °C: air is about $1.5\times10^{-5}$ m²/s and water about $1.0\times10^{-6}$ m²/s. Yes, by this measure air is "stickier" than water. Water has more viscosity, but far more inertia to go with it.

#### The No-Slip Wall and the Boundary Layer
At a solid surface, an ordinary fluid's velocity equals the surface's velocity. It sticks. That's the **no-slip condition**, and it's why dust stays on a fan blade spinning at full speed.

So the air touching a car door isn't moving relative to the door, while a few millimeters or centimeters out it's rushing past at full speed. The thin region in between is the **boundary layer**. Almost all friction drag is made there. Whether that layer stays attached or peels away (**separation**) decides much of the pressure drag too. In CFD, boundary layers are where your cells, your computing budget and your mistakes go.

For smooth laminar flow along a flat plate, the thickness at distance $x$ from the front edge is roughly $\delta \approx 5x/\sqrt{Re_x}$, with $Re_x = Ux/\nu$. For a 5 m/s breeze, 10 cm back from the edge:

$$
Re_x = \frac{5 \times 0.1}{1.51\times10^{-5}} \approx 33{,}000,
\qquad
\delta \approx \frac{5 \times 0.1}{\sqrt{33{,}000}} \approx 2.7\ \text{mm}
$$

Under three millimeters. If your cells are 5 mm tall, that boundary layer simply isn't in your simulation.

#### Laminar vs. Turbulent
Open a tap slightly and the stream is glassy: **laminar**. Open it fully and it goes rough and chaotic: **turbulent**. Turbulent flow is full of eddies at every size, it mixes far faster, and it can't be predicted in detail for long. Most flows engineers care about are turbulent, which is unlucky, because turbulence is also the hardest thing in CFD. Section 25 takes it on.

#### Compressibility
Squeeze a gas and its density changes. But when air merely flows around a slow object, the density barely moves, and pretending it's constant makes life much easier. That's **incompressible flow**. The rule of thumb is to treat gas flow as incompressible below about **Mach 0.3**, roughly 100 m/s in room-temperature air, where density changes stay under about 5%. Liquids are effectively incompressible in most problems.

> [!TIP]
> "Incompressible" describes the *flow*, not the *fluid*. Air is easy to compress in a bike pump, and it's still fine to model it as incompressible around your bike.

> **Try It Yourself (5 mins):** Water flows at 0.5 m/s along a flat plate. Estimate the laminar boundary-layer thickness 20 cm from the front edge. How many cells of height 0.2 mm would fit across it?

---

### 4. The Dimensionless Numbers That Decide Everything

Before you build a mesh, work out a handful of ratios. They tell you which physics matters, which simplifications are safe, and which published results you can compare against. They're also free, which makes them the best value in CFD.

The trick behind them is this. Measure every length in units of a typical length $L$, every speed in units of a typical speed $U$, and rewrite the equations. The units vanish, and only a few pure numbers are left. **Two flows with the same shape and the same dimensionless numbers behave the same way**, whatever their size. That's why a scale model in a tunnel can tell you about a full-size ship.

#### Reynolds: Inertia vs. Viscosity

$$
Re = \frac{UL}{\nu}
$$

High Reynolds number: the fluid's momentum wins, boundary layers are thin, and turbulence is likely. Low: viscosity wins, and everything is smooth and syrupy.

| Flow | U | L | Re, roughly |
| :--- | :--- | :--- | :--- |
| A swimming bacterium in water | 20 µm/s | 2 µm | 0.00004 |
| Our cavity in Part 3 | 1 | 1 | 100 to 1,000 |
| A golf ball in flight | 70 m/s | 43 mm | 200,000 |
| A car at highway speed | 30 m/s | 4 m | 8,000,000 |
| An airliner's wing at cruise | 250 m/s | 5 m | 30,000,000 |

Always say which length you used. Pipe flow uses the diameter and typically starts to transition around $Re \approx 2{,}300$. Flat plates use distance from the leading edge, and commonly transition somewhere around $5\times10^5$. Quoting "the" critical Reynolds number without a shape and a length is meaningless.

#### The Rest of the Family

| Number | Formula | The question it answers |
| :--- | :--- | :--- |
| **Mach** | $Ma = U/c$ | Fast compared with sound? Below 0.3, ignore compressibility |
| **Prandtl** | $Pr = \nu/\alpha$ | Does momentum or heat diffuse faster? Air ≈ 0.7, water ≈ 7 at 20 °C |
| **Strouhal** | $St = fL/U$ | How fast does an unsteady flow oscillate? |
| **Courant (CFL)** | $C = U\Delta t/\Delta x$ | How many cells does the flow cross per time step? |
| **Diffusion number** | $d = \nu\Delta t/\Delta x^2$ | How far does viscosity spread per time step? |
| **Cell Reynolds (Péclet)** | $Re_\Delta = U\Delta x/\nu$ | Is each cell dominated by flow or by viscosity? |
| **Nusselt** | $Nu = hL/k$ | How much better than pure conduction is heat transfer? |

Notice that three of those contain $\Delta x$ or $\Delta t$. They describe your *simulation*, not your fluid. Nature has no Courant number. (Warning: in turbulence and heat transfer, $\Delta$, $\alpha$, $k$ and $\varepsilon$ get reused for different things. Context decides, and nobody is going to fix it now.)

#### Worked Example: A Singing Antenna
Wind past a long cylinder sheds vortices left, right, left, right, with $St \approx 0.2$ over a wide range of Reynolds numbers. How fast does a 5 mm car antenna buzz at 30 m/s?

$$
f = \frac{St\,U}{D} \approx \frac{0.2 \times 30}{0.005} = 1200\ \text{Hz}
$$

That's an audible whistle. And the Reynolds number is $30 \times 0.005/1.5\times10^{-5} = 10{,}000$, so the $St \approx 0.2$ rule is fair game. In Part 3 you'll measure a Strouhal number from your own simulation, at a lower Reynolds number where it's a bit smaller.

> **Try It Yourself (10 mins):** You want to test a 1:10 scale model of a truck in a wind tunnel. The real truck does 25 m/s. (1) What tunnel speed matches the Reynolds number, using the same air? (2) Work out the Mach number at that speed. (3) What's the problem, and what could you change?

---

### 5. Conservation: The One Idea Behind All the Equations

Every equation in CFD is a bookkeeping statement about a box:

> *Rate of change inside the box = what flows in − what flows out + what's created inside.*

It works for money in a bank account, for people in a train station, and for mass, momentum and energy in a fluid. The box is called a **control volume**. In CFD you'll have a few million of them, and you'll call them cells.

#### Mass: The Continuity Equation
Take a small 2D box, $\Delta x$ wide and $\Delta y$ tall. Mass per second entering through the left face is density × speed × area, $\rho u\,\Delta y$. Through the right face, it leaves with whatever $\rho u$ is *there*. Do the same for bottom and top, divide by the box's area, shrink the box, and the differences turn into derivatives:

$$
\frac{\partial \rho}{\partial t} + \frac{\partial (\rho u)}{\partial x} + \frac{\partial (\rho v)}{\partial y} = 0
$$

Mass isn't created anywhere, so the right side is zero. If density is constant, it drops out completely:

$$
\frac{\partial u}{\partial x} + \frac{\partial v}{\partial y} = 0
\qquad\text{or}\qquad
\nabla\cdot\mathbf{u} = 0
$$

The quantity $\nabla\cdot\mathbf{u}$ is the **divergence**: net outflow per unit volume. The incompressible rule says that what comes in must go out, instantly, everywhere. Squeeze a garden hose and the water speeds up. It has no choice.

> [!NOTE]
> That little equation causes most of the trouble in Part 2. Notice that it has no time derivative and doesn't mention pressure at all. It's not a recipe for updating anything. It's a *rule the velocity has to obey at every instant*, and something has to enforce it.

#### Worked Example: Is This Flow Possible?
Someone hands you $u = 3x$, $v = -3y$. Check:

$$
\frac{\partial (3x)}{\partial x} + \frac{\partial (-3y)}{\partial y} = 3 - 3 = 0
$$

It's a legal incompressible flow: fluid comes down from above, hits a wall and spreads out sideways, called stagnation flow. Now try $u = 3x$, $v = 3y$. The divergence is 6, everywhere. Fluid is appearing out of nowhere. Not possible without a source at every point.

#### Why the Form Matters
The equation above is in **conservation form**: derivatives act on whole fluxes like $\rho u$. You could expand $\partial(\rho u)/\partial x$ with the product rule and get something that's mathematically equal. But once you cut space into cells, the two stop being equal, and only the conservation form guarantees that what leaves one cell arrives in the next. Section 12 shows a simulation where the "equivalent" form gets the answer completely wrong.

> **Try It Yourself (5 mins):** For an incompressible flow with $u = x^2 + y$, find a $v$ that makes it legal, choosing $v = 0$ along $y = 0$. Check it by taking the divergence.

---

### 6. Navier–Stokes, One Term at a Time

Now do the bookkeeping for **momentum**. Newton's second law for a blob of fluid says mass times acceleration equals the forces on it. For an incompressible Newtonian fluid with constant viscosity, divided through by density:

$$
\underbrace{\frac{\partial \mathbf{u}}{\partial t}}_{\text{unsteady}}
+ \underbrace{(\mathbf{u}\cdot\nabla)\mathbf{u}}_{\text{advection}}
= \underbrace{-\frac{1}{\rho}\nabla p}_{\text{pressure}}
+ \underbrace{\nu\nabla^2\mathbf{u}}_{\text{diffusion}}
+ \underbrace{\mathbf{g}}_{\text{body force}}
$$

Pair it with $\nabla\cdot\mathbf{u} = 0$ and you have the **incompressible Navier–Stokes equations**. That's the mountain. Here it is in plain words.

| Term | In plain words | What it does to your simulation |
| :--- | :--- | :--- |
| $\partial\mathbf{u}/\partial t$ | How velocity changes at a fixed spot | Zero if the flow is steady |
| $(\mathbf{u}\cdot\nabla)\mathbf{u}$ | The flow carries its own momentum along | **Nonlinear.** Source of turbulence, shocks and most blow-ups |
| $-\nabla p/\rho$ | Fluid gets pushed from high pressure to low | Links every cell to every other cell |
| $\nu\nabla^2\mathbf{u}$ | Friction smooths out velocity differences | Stabilizing, but limits explicit time steps |
| $\mathbf{g}$ | Gravity, buoyancy and other forces on the whole blob | Often absorbed into pressure when density is constant |

In 2D, written out for the $x$ direction, there's nothing mysterious left:

$$
\begin{aligned}
\frac{\partial u}{\partial t} + u\frac{\partial u}{\partial x} + v\frac{\partial u}{\partial y}
= -\frac{1}{\rho}\frac{\partial p}{\partial x}
+ \nu\left(\frac{\partial^2 u}{\partial x^2} + \frac{\partial^2 u}{\partial y^2}\right)
\end{aligned}
$$

#### The Term That Causes the Trouble
Stand on a bridge over a narrowing river. At any fixed point the speed never changes, so $\partial u/\partial t = 0$. Yet a leaf floating by *accelerates* as it enters the narrow part. That acceleration, felt by the moving fluid because it travels to a place where the velocity is different, is the advection term.

It's nonlinear, because velocity multiplies its own gradient. Double the velocity and this term quadruples. That one feature is why there's no general formula for solutions, why small disturbances can grow into turbulence, and why a million-dollar prize is still on offer from the Clay Mathematics Institute for proving that smooth 3D solutions always exist (or finding one that doesn't). You're about to compute approximate solutions to equations whose exact ones aren't fully understood. Enjoy that.

#### What Pressure Really Does Here
In incompressible flow, pressure isn't really the thermodynamic pressure from chemistry class. It's an enforcer. It takes on whatever value is needed, everywhere at once, so that the velocity stays divergence-free. Push fluid toward a wall and pressure rises just enough to turn it aside. Only pressure *differences* matter, so codes make you pin down a reference value somewhere.

#### A Sanity Check with an Exact Solution
Fluid between two fixed plates a distance $H$ apart, driven by a constant pressure gradient $-dp/dx = G$, settles to a steady state with only $u(y)$. Advection is zero, the time term is zero, and the equation collapses to $0 = G + \mu\,u''(y)$. Integrate twice with $u = 0$ at both walls:

$$
u(y) = \frac{G}{2\mu}\,y\,(H - y)
$$

That's **plane Poiseuille flow**, a parabola. Its peak is at the middle, $u_{\max} = GH^2/(8\mu)$, and the average is two-thirds of the peak. Every new solver should be made to reproduce it. If your code can't draw a parabola, it isn't ready for a car.

> **Try It Yourself (10 mins):** Two plates, the bottom fixed and the top sliding at speed $U$, with no pressure gradient (this is **Couette flow**). Which terms of the $x$ equation survive? Solve for $u(y)$. What's the shear stress on the bottom plate?

---

### 7. Energy, Equations of State, and the Ladder of Simplifications

#### The Energy Equation
Same bookkeeping, third conserved thing. For a constant-property fluid at low speed, temperature obeys:

$$
\frac{\partial T}{\partial t} + \mathbf{u}\cdot\nabla T = \alpha\nabla^2 T + \frac{q}{\rho c_p}
$$

The flow carries heat, conduction spreads it, and $q$ is any heating per unit volume. The **thermal diffusivity** $\alpha = k/(\rho c_p)$ plays exactly the role $\nu$ plays for momentum. If the temperature differences are too small to push the fluid around, you can solve the flow first and the temperature afterward.

#### When Density Changes, You Need More
In high-speed gas flow, density is an unknown too. Now you solve for density, momentum and total energy together, and you need one more relationship to close the system: an **equation of state**. For air under ordinary conditions that's the ideal gas law, $p = \rho R T$. Mass, momentum, energy and state are now all tangled together, and pressure becomes real thermodynamics again.

#### The Ladder
Nobody solves the full equations when a simpler set will do. Think of it as a ladder. Start on the lowest rung that contains the physics you need.

| Rung | What you drop | Good for | Can't do |
| :--- | :--- | :--- | :--- |
| **Potential flow** | Viscosity and rotation | Quick lift estimates, streamlined shapes | Drag from friction, separation |
| **Euler equations** | Viscosity and heat conduction | Shocks, high-speed gas flow | Boundary layers |
| **Stokes flow** | Advection | Microfluidics, very slow or tiny flows | Anything with noticeable inertia |
| **Incompressible Navier–Stokes, laminar** | Density changes | Low Re: small channels, our cavity | Turbulence at practical cost |
| **RANS** (Section 26) | All detail of turbulent fluctuations | Most industrial CFD | Accurate unsteady separation |
| **LES** (Section 25) | Only the smallest eddies | Unsteady, separated, noisy flows | Cheap answers |
| **DNS** (Section 25) | Nothing | Research at modest Re | Your car |

> [!TIP]
> **Dimensions are a rung too.** A 2D or axisymmetric simulation can be hundreds of times cheaper than a 3D one. But real wakes and all real turbulence are three-dimensional, so a 2D run of a turbulent flow isn't a cheap approximation of the 3D one. It's a different flow.

> **Try It Yourself (5 mins):** Choose the lowest sensible rung for each: (1) ink in a channel 100 µm wide moving at 1 mm/s; (2) the shock pattern on a supersonic wedge; (3) average drag of a delivery van; (4) wind noise from a van's mirror.

## Part 2: Turning Calculus into Arithmetic

### 8. Three Ways to Chop Up Space

A computer can't store a velocity at every point, because there are infinitely many. So we store numbers at a finite set of places and turn derivatives into arithmetic between them. That step is called **discretization**, and there are three big families.

#### Finite Differences: Neighbors on a Grid
Store values at grid points and replace each derivative with a difference, straight from the definition in calculus class:

$$
\frac{\partial u}{\partial x} \approx \frac{u_{i+1} - u_{i-1}}{2\Delta x},
\qquad
\frac{\partial^2 u}{\partial x^2} \approx \frac{u_{i+1} - 2u_i + u_{i-1}}{\Delta x^2}
$$

How wrong are they? Expand $u_{i+1}$ and $u_{i-1}$ in Taylor series and subtract. For the first one, the leftover starts with $\frac{\Delta x^2}{6}u'''$. We say it's **second-order accurate**: halve the spacing and the error drops by a factor of four. The simpler one-sided difference $(u_i - u_{i-1})/\Delta x$ is only **first-order**, so halving the spacing just halves the error.

#### Finite Volumes: Honest Accounting
Go back to Section 5. Divide space into cells, store the *average* in each, and update it using the fluxes through its faces. In 1D, for a quantity $u$ with flux $F$:

$$
\frac{u_i^{\,n+1} - u_i^{\,n}}{\Delta t} = -\frac{F_{i+1/2} - F_{i-1/2}}{\Delta x}
$$

Each face's flux is computed once and used twice, subtracted from one cell and added to the neighbor. So nothing can leak, to the last digit, even on a terrible mesh. The method also doesn't care about cell shape, which is why most general CFD codes, including OpenFOAM, Fluent, Star-CCM+ and SU2, are finite-volume codes at heart.

#### Finite Elements: Fit Functions, Not Points
Assume the solution is a sum of simple shape functions, one bump per node, and choose the coefficients so that the equation holds in an averaged sense. It has beautiful mathematics, handles complex shapes naturally, and reaches high order cleanly. It rules structural analysis, and it's the natural choice when fluids and structures interact. COMSOL is built on it, and high-order research codes use close relatives.

| | Finite difference | Finite volume | Finite element |
| :--- | :--- | :--- | :--- |
| **Stores** | Point values | Cell averages | Coefficients of shape functions |
| **Conserves exactly?** | Only if written carefully | Yes, by construction | Globally; cell by cell needs care |
| **Awkward shapes** | Painful | Natural | Natural |
| **High order** | Easy on neat grids | Hard work | Natural |
| **Typical home** | DNS, weather, teaching | Most engineering CFD | Structures, multiphysics, research |

On a uniform grid the first two often produce *the same arithmetic*. Our Part 3 solver can be read either way.

> [!NOTE]
> **There are roads without a mesh of this kind,** too: spectral methods (sums of waves, extraordinarily accurate in simple boxes), particle methods such as smoothed-particle hydrodynamics, and lattice Boltzmann, which gets Section 32.

> **Try It Yourself (10 mins):** For $f(x) = \sin x$ at $x = 1$, compute the one-sided and the centered difference with $h = 0.1$ and $h = 0.05$. The exact answer is $\cos 1 = 0.540302$. By what factor does each error shrink?

---

### 9. Advection: The Simplest Equation That Fights Back

Drop everything from Navier–Stokes except "stuff gets carried along at speed $a$":

$$
\frac{\partial u}{\partial t} + a\frac{\partial u}{\partial x} = 0
$$

The exact solution is trivial: whatever shape you start with slides sideways, unchanged. It looks like the easiest problem in CFD. It's actually where most of the lessons are.

#### Attempt 1: The Obvious Scheme, Which Explodes
Centered difference in space, simple step forward in time. (This is **FTCS**, for forward-time, centered-space.) With Courant number $C = a\Delta t/\Delta x$:

$$
u_i^{\,n+1} = u_i^{\,n} - \frac{C}{2}\left(u_{i+1}^{\,n} - u_{i-1}^{\,n}\right)
$$

It's second-order in space and utterly useless. It's **unconditionally unstable**: any time step, however small, makes some wiggles grow until they swamp everything. (With some viscosity added it becomes usable, as Section 11 explains.)

#### Attempt 2: Look Upwind
Ask a physical question. If the flow goes left to right, where does the information at point $i$ come from? From the *left*. So use only the left neighbor:

$$
u_i^{\,n+1} = u_i^{\,n} - C\left(u_i^{\,n} - u_{i-1}^{\,n}\right)
$$

That's **upwinding**, and it's stable as long as $0 \le C \le 1$. You can see why by rewriting it as $u_i^{\,n+1} = (1-C)\,u_i^{\,n} + C\,u_{i-1}^{\,n}$. The new value is a weighted average of two old ones, so it can never overshoot either of them. When $C = 1$, the fluid moves exactly one cell per step and the answer is *perfect*.

#### Attempt 3: Lax–Wendroff
Use a Taylor series in time as well, and you get a second-order scheme:

$$
u_i^{\,n+1} = u_i^{\,n} - \frac{C}{2}\left(u_{i+1}^{\,n} - u_{i-1}^{\,n}\right) + \frac{C^2}{2}\left(u_{i+1}^{\,n} - 2u_i^{\,n} + u_{i-1}^{\,n}\right)
$$

#### Race Them
Here's the update function from `code/oned.py`, with all four schemes. The last one is explained in the next section.

```python
def advect(u, c, scheme):
    """One step of u_t + a u_x = 0 at Courant number c (a > 0), periodic."""
    left, right = np.roll(u, 1), np.roll(u, -1)
    if scheme == "ftcs":                     # centered space, forward Euler time
        return u - 0.5 * c * (right - left)
    if scheme == "upwind":
        return u - c * (u - left)
    if scheme == "lax-wendroff":
        return u - 0.5 * c * (right - left) + 0.5 * c**2 * (right - 2 * u + left)
    if scheme == "tvd":                      # Lax-Wendroff with a van Leer limiter
        d = right - u
        r = np.roll(d, 1) / np.where(np.abs(d) < 1e-14, 1e-14, d)
        phi = (r + np.abs(r)) / (1 + np.abs(r))
        flux = u + 0.5 * (1 - c) * phi * d   # flux through each right-hand face
        return u - c * (flux - np.roll(flux, 1))
    raise ValueError(scheme)
```

Send a smooth bump and a square block once around a periodic track of 200 cells at $C = 0.5$. Both start with a peak of 1.

```bash
uv run --no-project --with numpy python oned.py
```

```text
One trip round the domain, n=200, Courant number 0.5
  ftcs          min=-1.02e+18  max= 1.01e+18  bump peak= 2.58e+17
  upwind        min= 0.000138  max=    0.988  bump peak=    0.577
  lax-wendroff  min=   -0.232  max=     1.23  bump peak=    0.979
  tvd           min=  6.6e-14  max=        1  bump peak=    0.927
```

FTCS reached a billion billion. Upwind stayed calm but flattened the bump to 58% of its height. Lax–Wendroff kept the bump and invented values of −0.23 and 1.23 near the block's edges.

![Three panels comparing schemes after one lap. Upwind smears a bump and a square block; Lax-Wendroff adds wiggles behind the block; the limited scheme stays close to the exact dashed line.](figures/fig02_advection_schemes.svg)

*Figure 1. Same equation, same grid, same time step. Every scheme has a personality.*

> **Try It Yourself (10 mins):** In `code/`, run upwind at `c=1.0` and at `c=1.1` and print the smallest and largest values:
> ```python
> from oned import advect_once_around
> for c in (1.0, 1.1):
>     x, u = advect_once_around(c=c, scheme="upwind")
>     print(c, u.min(), u.max())
> ```
> Explain both results using the weighted-average form of the scheme.

---

### 10. Numerical Diffusion, Dispersion, and Having It Both Ways

#### Your Scheme Is Solving a Different Equation
Where did upwind's smearing come from? The equation has no viscosity in it. Put Taylor series into the upwind formula, collect the leftovers, and you find that the scheme is actually a *better* approximation of this equation than of the one you wanted:

$$
\frac{\partial u}{\partial t} + a\frac{\partial u}{\partial x}
= \underbrace{\frac{a\,\Delta x}{2}(1 - C)}_{\nu_{\text{num}}}\frac{\partial^2 u}{\partial x^2} + \dots
$$

That's a diffusion term. The grid has added its own viscosity, called **numerical diffusion**. This trick of asking "what am I *really* solving?" is the **modified equation**, and it's one of the most useful ideas in CFD.

#### Worked Example: Predict the Damage
Our test had $a = 1$, $\Delta x = 1/200$, $C = 0.5$, so

$$
\nu_{\text{num}} = \frac{1 \times 0.005}{2}(1 - 0.5) = 0.00125
$$

A Gaussian bump $e^{-(x/w)^2}$ that diffuses for time $t$ has its peak lowered to $w/\sqrt{w^2 + 4\nu t}$. Ours had $w = 0.05$ and traveled for $t = 1$:

$$
\frac{0.05}{\sqrt{0.0025 + 4(0.00125)(1)}} = \frac{0.05}{\sqrt{0.0075}} = 0.577
$$

The program printed 0.577. We just predicted a simulation's *error* to three digits with a pocket calculator.

Now make it real. Air at 30 m/s on 5 mm cells with first-order upwinding gives a numerical viscosity of up to $30\times0.005/2 = 0.075$ m²/s. The real viscosity of air is 0.000015. The simulated fluid is about *five thousand times* stickier than air. That's why experienced people wince when they see "first-order upwind" in a final result.

#### Dispersion: The Wiggles
Lax–Wendroff's leading error is a *third* derivative. Odd derivatives don't smear. They make waves of different lengths travel at different speeds, which is called **dispersion**. A sharp edge is built from many wavelengths, and when the short ones lag behind, you see ripples.

| Leading error | What you see | Nickname |
| :--- | :--- | :--- |
| Even derivative (2nd, 4th) | Smearing, lost peaks, weak vortices | Numerical **diffusion** |
| Odd derivative (3rd) | Ripples near sharp changes, over- and undershoots | Numerical **dispersion** |

#### Can You Have Sharp *and* Smooth?
Not with a fixed recipe. **Godunov's theorem** says that any *linear* scheme that never creates new wiggles is at most first-order accurate. The escape is in the word *linear*. Let the scheme look at the solution and change its mind: use the accurate formula where things are smooth, and slide toward upwind near a jump. The switch is a **limiter**, and the results are called **high-resolution** or **TVD** (total variation diminishing) schemes. In our test the limited scheme kept 93% of the bump and produced no wiggles at all.

That's what you're choosing when a commercial code offers "second-order upwind" with a limiter, or OpenFOAM offers `limitedLinear`. It's the standard working choice.

> [!TIP]
> **A sound routine:** start a hard case with first-order upwind, because it's robust. Then switch to a second-order scheme and continue to the final answer. Report the second-order one. If the two agree closely, good. If they don't, the first one was mostly showing you numerical viscosity.

> **Try It Yourself (10 mins):** Using the peak formula, predict the bump's height after one lap for upwind at $C = 0.9$, still on 200 cells. Then check it by running `advect_once_around(c=0.9)` and looking at the peak for $x < 0.45$. (For $C=0.9$ the program does 222 steps, almost exactly one lap.)

---

### 11. Stability: Why Simulations Explode

A scheme is **stable** if small errors stay small. Unstable schemes take the invisible rounding errors in the sixteenth digit and multiply them each step until they're the only thing left. When someone says a run "blew up", this is usually what happened.

#### The CFL Condition
Physical signals travel a distance $a\Delta t$ per step. A simple explicit scheme only looks one cell to each side. If the signal crosses more than one cell per step, the true answer depends on data the scheme never looked at. It can't possibly be right. So:

$$
C = \frac{a\,\Delta t}{\Delta x} \le 1
$$

This is the **Courant–Friedrichs–Lewy (CFL) condition**. It's *necessary* for explicit schemes and not always sufficient, since FTCS advection fails at any $C$. For compressible flow, the speed that counts is the fastest wave, $|u| + c$, where $c$ is the speed of sound.

#### The Diffusion Limit, Which Is Nastier
For explicit diffusion, $u_i^{\,n+1} = u_i^{\,n} + d\,(u_{i+1}^{\,n} - 2u_i^{\,n} + u_{i-1}^{\,n})$ with $d = \nu\Delta t/\Delta x^2$, the limit is:

$$
d \le \tfrac12 \ \text{(1D)}, \qquad d \le \tfrac14 \ \text{(2D)}, \qquad d \le \tfrac16 \ \text{(3D, uniform cells)}
$$

Look at the $\Delta x^2$. Halve the cell size and the allowed time step drops by *four*. Here's a spike left to diffuse for 60 steps, from the same `oned.py` run:

```text
Explicit diffusion of a spike, 60 steps
  d=0.4: min=0.000119 max=0.0574
  d=0.5: min=5.16e-12 max=0.103
  d=0.6: min=-3.21e+07 max=3.25e+07
```

From 0.5 to 0.6 the answer goes from fine to 32 million. There's no gentle warning zone.

#### Where the Limit Comes From
**Von Neumann analysis** is the standard tool, and the idea is simple. Feed the scheme a single wave, $u_i^{\,n} = G^n e^{\mathrm{i}\,i\theta}$, and see whether one step multiplies its size by more than 1. For the diffusion scheme:

$$
G = 1 - 4d\,\sin^2(\theta/2)
$$

The worst case is the shortest wave the grid can hold, the zigzag with $\theta = \pi$, where $G = 1 - 4d$. We need $|G| \le 1$, which gives $d \le \tfrac12$. That's why blow-ups so often start as a **checkerboard pattern**. The shortest wave is the first to go.

#### Both Together
Our solver in Part 3 uses forward Euler in time and centered differences for *both* advection and diffusion. Advection alone would be unstable, and viscosity has to rescue it. The requirement is that time-stepping's "negative viscosity" stays smaller than the real one:

$$
\Delta t \le \frac{2\nu}{u^2 + v^2}
$$

So three limits apply at once and the smallest wins. It has a surprising consequence. *Lowering* viscosity makes this combination less stable, not more.

```python
def stable_dt(h, nu, speed=1.0, safety=0.8):
    """Smallest of the diffusion, CFL and Euler+central limits, with a margin."""
    return safety * min(0.25 * h**2 / nu, h / (2 * speed), 2 * nu / (2 * speed**2))
```

#### Worked Example: Pick a Time Step
A 2D run with $\Delta x = 1/64$, $\nu = 0.01$, and top speed 1 (allowing for both components to reach it):

$$
\begin{aligned}
\text{diffusion: } & \frac{\Delta x^2}{4\nu} = \frac{(1/64)^2}{0.04} = 0.0061 \\
\text{CFL: } & \frac{\Delta x}{2U} = \frac{1/64}{2} = 0.0078 \\
\text{Euler + central: } & \frac{2\nu}{2U^2} = 0.01
\end{aligned}
$$

Diffusion wins with 0.0061. With a 20% safety margin that's 0.0049, which is the `dt=4.88e-03` printed back in Section 2.

> **Try It Yourself (5 mins):** Repeat the worked example for $\Delta x = 1/128$ and $Re = 1000$ ($\nu = 0.001$). Which limit wins now? How many steps does it take to reach $t = 60$?

---

### 12. Burgers' Equation: Where Shocks Come From

Make the wave carry *itself*. Replace the fixed speed $a$ with $u$:

$$
\frac{\partial u}{\partial t} + u\frac{\partial u}{\partial x} = \nu\frac{\partial^2 u}{\partial x^2}
$$

This is **Burgers' equation**, the one-dimensional pet version of Navier–Stokes. It has the same nonlinear advection and the same diffusion, with no pressure.

Since faster fluid catches slower fluid ahead of it, a gentle slope steepens like a wave approaching a beach. With no viscosity ($\nu = 0$) it becomes a jump in finite time. That's a **shock**, and it's the reason supersonic flow needs special care. With viscosity, the front settles at a thin but finite width, where steepening and smoothing balance.

#### Conservation Form or Bust
By the chain rule, $u\,\partial u/\partial x$ is the same as $\partial(\tfrac12 u^2)/\partial x$. So these two upwind schemes should be interchangeable, right?

$$
\begin{aligned}
\text{conservative: } \quad & u_i \leftarrow u_i - \frac{\Delta t}{\Delta x}\left(\tfrac12 u_i^2 - \tfrac12 u_{i-1}^2\right)\\
\text{not conservative: } \quad & u_i \leftarrow u_i - \frac{\Delta t}{\Delta x}\,u_i\,(u_i - u_{i-1})
\end{aligned}
$$

Start with $u = 1$ on the left, $u = 0$ on the right, and the jump at $x = 0.25$. Theory says the jump moves at the average of the two values, 0.5. So at $t = 0.5$ it belongs at $x = 0.5$:

```text
Burgers shock position at t=0.5 (exact: 0.25 + 0.5*0.5 = 0.500)
  conservative=True  shock at x=0.502
  conservative=False shock at x=0.253
```

The second scheme's shock *never moved*. It's stuck in its starting cell. In the first zero cell, $u_i = 0$ multiplies everything, so nothing ever happens there. Both schemes were stable, both pictures look crisp, and refining the grid doesn't fix the wrong one.

> [!CAUTION]
> **This is the scariest kind of error in CFD:** smooth, stable, convincing and wrong. Stability tells you a simulation won't explode. It says nothing about whether it's heading for the right answer.

The **Lax–Wendroff theorem** is the good news. If a *conservative* scheme converges as the grid is refined, it converges to a genuine solution of the conservation law, with shocks moving at the right speed. (Picking out the physically correct one can take an extra condition about entropy.) That's the deep reason finite volumes rule compressible flow.

> **Try It Yourself (10 mins):** For Burgers' equation, what speed does a shock have between $u = 3$ on the left and $u = 1$ on the right? Now suppose the left is 1 and the right is 3. Sketch what happens. Is there still a shock?

---

### 13. Time: Explicit, Implicit, Steady

#### Explicit: Cheap Steps, Short Steps
Everything so far has been **explicit**. The new value depends only on old, known values, so each step is a quick sweep of arithmetic. The price is the stability limits of Section 11.

#### Implicit: Expensive Steps, Long Steps
An **implicit** scheme evaluates the right-hand side at the *new* time. For diffusion:

$$
u_i^{\,n+1} = u_i^{\,n} + d\left(u_{i+1}^{\,n+1} - 2u_i^{\,n+1} + u_{i-1}^{\,n+1}\right)
$$

Now each unknown depends on its unknown neighbors, so every step means solving a linear system. In return, this scheme (**backward Euler**) is stable for *any* time step. `code/implicit.py` lets a sine-shaped temperature decay and compares the peak with the exact answer:

```text
explicit d=0.5   steps= 2000  computed/exact = 0.9998
explicit d=0.51  steps= 1961  computed/exact = 4.952e+15
implicit d=0.5   steps= 2000  computed/exact = 1
implicit d=10    steps=  100  computed/exact = 1.005
implicit d=100   steps=   10  computed/exact = 1.047
```

Explicit at $d = 0.51$ is a disaster. Implicit at $d = 100$ takes ten steps and is under 5% off. For many problems that's an excellent trade.

> [!CAUTION]
> **Stable isn't the same as accurate.** An implicit scheme will happily take a time step so large that it blurs right over the vortex shedding you wanted to see. To *resolve* an oscillation, plan on several dozen steps per period or more, whatever the stability limit allows.

#### The Common Schemes

| Scheme | Order in time | Type | Used for |
| :--- | :--- | :--- | :--- |
| Forward Euler | 1 | Explicit | Teaching, and marching to steady state |
| Runge–Kutta (RK3, RK4) | 3, 4 | Explicit | Compressible flow, LES, DNS |
| Adams–Bashforth 2 | 2 | Explicit | Advection in incompressible codes (our cylinder) |
| Backward Euler | 1 | Implicit | Robust, damps everything |
| Crank–Nicolson | 2 | Implicit | Diffusion terms; may ring on sharp data |
| BDF2 | 2 | Implicit | The general-purpose unsteady choice |

A favorite compromise, **IMEX**, treats advection explicitly and diffusion implicitly, so the nasty $\Delta x^2$ limit goes away.

#### Steady or Unsteady?
If the flow settles down, you can skip the history and hunt for the final state, by dropping $\partial/\partial t$ and iterating. That's a **steady** solver. It's far cheaper than following every wobble, and for average drag of a streamlined shape it's a fine choice.

But some flows never settle. Ask a steady solver for the flow behind a cylinder at $Re = 100$ and you'll get residuals that bounce around forever, or a neat symmetric answer that doesn't exist in nature. **When a steady run won't converge, one real possibility is that the flow isn't steady.**

> **Try It Yourself (5 mins):** You want to capture vortex shedding at about 20 Hz with 50 steps per cycle. Cells are 2 mm and the flow is 10 m/s. What time step does accuracy want? What does $C \le 1$ allow? Which one decides?

---

### 14. The Pressure Problem: Projection, SIMPLE and PISO

Here's the puzzle at the heart of incompressible CFD. We have equations that update $u$ and $v$. There's no equation that updates $p$. And there's a leftover rule, $\nabla\cdot\mathbf{u} = 0$, with nobody assigned to enforce it.

You've already met the resolution in Section 6. Pressure is whatever it must be to keep the velocity divergence-free. So let's *find* that pressure.

#### The Projection Method
Split each time step in three.

**Step 1: Guess, ignoring pressure.** Apply advection and diffusion only:

$$
\mathbf{u}^* = \mathbf{u}^n + \Delta t\left[-(\mathbf{u}\cdot\nabla)\mathbf{u} + \nu\nabla^2\mathbf{u}\right]^n
$$

This $\mathbf{u}^*$ has the right swirl, but it breaks the rule. Fluid piles up in some cells and drains from others.

**Step 2: Find the pressure that repairs it.** We want $\mathbf{u}^{n+1} = \mathbf{u}^* - \frac{\Delta t}{\rho}\nabla p$ to be divergence-free. Take the divergence of both sides, set $\nabla\cdot\mathbf{u}^{n+1} = 0$, and out pops an equation for $p$:

$$
\nabla^2 p = \frac{\rho}{\Delta t}\nabla\cdot\mathbf{u}^*
$$

It's a **Poisson equation**. The source term is the mess we made in Step 1.

**Step 3: Correct.** Subtract the pressure gradient, and the velocity obeys continuity.

```mermaid
flowchart LR
  A["Velocity now"] --> B["1. Predict without pressure"]
  B --> C["2. Solve for pressure"]
  C --> D["3. Correct velocity"]
  D -->|"next time step"| A
```

Geometrically, it finds the closest divergence-free field to $\mathbf{u}^*$, which is why it's called a projection. And notice what the Poisson equation implies: a change anywhere alters pressure *everywhere*, at once. In an incompressible world, sound travels infinitely fast. It's also why Step 2 usually eats most of the run time.

#### The Checkerboard Trap
Store $p$ and $u$ at the same points, use centered differences, and something ugly appears. The pressure gradient at point $i$ uses $p_{i+1} - p_{i-1}$ and skips $p_i$ itself. A pressure field that zigzags 100, 0, 100, 0 looks *perfectly flat* to that formula. Garbage pressure goes undetected.

Two cures:

- **Staggered grid** (Harlow and Welch, 1965): keep pressure at cell centers and velocities on the faces between them. Neighboring pressures drive the velocity between them, so there's nowhere for the zigzag to hide. That's our choice in Part 3.
- **Rhie–Chow interpolation** (1983): keep everything at cell centers, but compute face velocities with a correction that senses the zigzag. Most general-purpose codes do this, because staggering is miserable on unstructured meshes.

#### SIMPLE, PISO and PIMPLE
Commercial and general codes use close relatives, built for implicit solves.

| Algorithm | The idea | Use it for |
| :--- | :--- | :--- |
| **SIMPLE** | Guess pressure, solve momentum, correct both, repeat. Changes are damped with **under-relaxation** | Steady flow |
| **PISO** (Issa, 1986) | One momentum solve, then two or more pressure corrections per time step | Unsteady flow, small time steps ($C \lesssim 1$) |
| **PIMPLE** | PISO wrapped in SIMPLE-style outer loops | Unsteady flow, bigger time steps |
| **Coupled** | Solve velocity and pressure in one big system | Fewer iterations, more memory |

SIMPLE stands for Semi-Implicit Method for Pressure-Linked Equations. The names are a mouthful, but the loop is always *predict, find pressure, correct*.

**Under-relaxation** deserves a word, since you'll be turning that knob. Instead of accepting the new value, you take a fraction $\alpha$ of the change. Common SIMPLE starting points are about 0.3 for pressure and 0.7 for velocity. Smaller is steadier and slower. For a steady problem it changes the *path*, not the converged destination.

> **Try It Yourself (10 mins):** Take four cells in a row with pressures 100, 0, 100, 0, repeating forever, and spacing 1. Compute the pressure gradient at each cell using $(p_{i+1} - p_{i-1})/2$. Then compute it at each *face* using $p_{i+1} - p_i$. What does each formula "see"?

---

### 15. Solving Big Linear Systems Without Crying

The pressure equation is one linear equation per cell. In 2D, on square cells of size $h$:

$$
\frac{p_{i+1,j} + p_{i-1,j} + p_{i,j+1} + p_{i,j-1} - 4p_{i,j}}{h^2} = f_{i,j}
$$

A million cells means a million equations in a million unknowns. But each involves only five of them, so the matrix is almost entirely zeros. It's **sparse**, and you'd never store the zeros. (*The "Pro Enough" Guide to Linear Algebra* covers the matrix side.)

#### Four Generations of Solver

**Jacobi.** Solve each equation for its own center value using the neighbors' old values. Repeat. It's beautifully simple and painfully slow, since information moves one cell per sweep. A **Gauss–Seidel** sweep, which uses new values as soon as it has them, roughly halves the count.

**Conjugate gradient (CG).** Treat the problem as finding the bottom of a bowl, and pick search directions cleverly so you never undo earlier progress. It needs a symmetric positive-definite matrix, which the pressure equation provides (after a sign flip). With a **preconditioner** to round out the bowl, it's a workhorse. Non-symmetric systems, such as implicit advection, use cousins like **BiCGStab** and **GMRES**.

**Multigrid.** Here's the lovely idea. Jacobi is terrible at smooth errors but *excellent* at killing jagged ones. And a smooth error on a fine grid looks jagged on a coarse grid. So: smooth a little, pass what's left to a grid twice as coarse, solve it there (by the same trick), bring the correction back, smooth again. One round trip is a **V-cycle**. **Algebraic multigrid (AMG)** does it using only the matrix, so it works on messy meshes.

**Fast direct solvers.** On a plain uniform box, a fast Fourier or cosine transform solves the equation *exactly* in one shot. It isn't general, but when it fits it's unbeatable, and it's what we'll use in Part 3.

#### Watch Them Race
`code/poisson.py` runs the first three on the same problem until the residual drops a million-fold. The columns show iterations and seconds:

```text
     n     Jacobi          CG     multigrid V-cycles
    31   2172 ( 0.052s)     82 ( 0.002s)      7 ( 0.005s)
    63   8346 ( 0.285s)    164 ( 0.006s)      7 ( 0.005s)
   127  30945 ( 2.420s)    322 ( 0.031s)      7 ( 0.011s)
   255 120903 (34.578s)    636 ( 0.189s)      7 ( 0.023s)
```

Read down the columns. Double the grid in each direction and Jacobi needs about four times the iterations, CG about twice, and multigrid needs *the same seven*. On the largest grid that's 35 seconds against 23 milliseconds. Your timings will differ, but the pattern won't. No faster computer beats a better algorithm.

#### Residuals: What They Do and Don't Say
The **residual** is what's left over when you put the current guess back into the equation. Codes plot it, and it had better go down. But a small residual only means you've solved *the algebra* well. If the mesh is coarse or the boundary conditions are wrong, you've found a precise solution to the wrong problem.

> **Try It Yourself (5 mins):** From the table, estimate how many iterations Jacobi and CG would need at $n = 1023$. If one Jacobi sweep at that size took 5 ms, how long would the solve take? Remember that a flow solver does this *every time step*.

## Part 3: Build a Solver, Then Put It on Trial

### 16. Meet the Project

Priya is a mechanical engineering student whose professor has a rule: nobody touches the commercial CFD package until they've written a solver small enough to understand. So over the next eight sections, we'll follow along and build one. The plan:

1. Write a 2D incompressible Navier–Stokes solver in NumPy (Sections 17–19).
2. Compare it, number by number, with a benchmark published in 1982 (Section 20).
3. Find out how accurate it is without knowing the answer (Section 21).
4. Reuse it for a cylinder that sheds vortices, and compare the shedding rate with published values (Sections 22–23).
5. Set up the same cavity in OpenFOAM (Section 24).

#### The Lid-Driven Cavity
Picture a square box full of fluid. Three walls stand still. The lid slides to the right at constant speed, forever, dragging fluid with it. The fluid hits the right wall, turns down, and circulates.

Nobody needs this device. It's popular because it's the "hello world" of CFD: trivial geometry, no inflow or outflow to argue about, and surprisingly rich flow, with one big vortex and smaller counter-rotating ones in the corners. And excellent benchmark data exists.

We'll work in dimensionless units: box side 1, lid speed 1, density 1. The only number left is

$$
Re = \frac{UL}{\nu} = \frac{1}{\nu}
$$

So $Re = 100$ means $\nu = 0.01$. Whether it's a 10-meter tank of syrup or a 1-millimeter pocket of water, if $Re$ matches, the picture matches.

#### What Do We Expect?
Before running anything, write down predictions. It's a habit that catches more mistakes than any debugger.

- The big vortex turns clockwise, because the lid moves right.
- Its center sits above the middle at low $Re$ and moves toward the middle as $Re$ rises.
- No speed anywhere exceeds the lid's speed of 1.
- The flow becomes steady at both $Re = 100$ and $Re = 1000$.

If the simulation disagrees with any of these, we'll assume the bug is ours.

> **Try It Yourself (5 mins):** Real units, please. A square channel with sides of 2 mm holds water ($\nu = 1.0\times10^{-6}$ m²/s) and has a moving lid. What lid speed gives $Re = 100$? And if a dimensionless run reports the state at $t = 20$, how many seconds is that?

---

### 17. The Grid, the Walls, and the Ghosts

#### A Staggered Grid
We'll use the Harlow–Welch arrangement from Section 14. Pressure lives at cell centers, $u$ on the vertical faces, and $v$ on the horizontal ones.

![A small block of grid cells with pressure dots at the centers, horizontal u arrows on the vertical faces and vertical v arrows on the horizontal faces. One cell is outlined.](figures/fig03_staggered_grid.svg)

*Figure 2. The staggered grid. Each cell owns its pressure and shares its four face velocities with its neighbors.*

Look at the outlined cell. Its net outflow is just right face minus left face, plus top minus bottom. No averaging needed:

$$
(\nabla\cdot\mathbf{u})_{i,j} = \frac{u_{i+1,j} - u_{i,j}}{h} + \frac{v_{i,j+1} - v_{i,j}}{h}
$$

The pressure difference between two cells sits right on the face it needs to push. Everything clicks together.

#### Ghost Cells: Faking the Walls
Two kinds of wall condition come up.

**Velocity *through* a wall** is easy. The left wall lies exactly on a line of $u$ faces, so set those to 0.

**Velocity *along* a wall** is trickier. The nearest $u$ values sit half a cell away from the lid, not on it. So we add a row of imaginary **ghost** values outside, chosen so that the average across the wall equals the wall speed:

$$
\frac{u_{\text{ghost}} + u_{\text{inside}}}{2} = U_{\text{wall}}
\quad\Rightarrow\quad
u_{\text{ghost}} = 2U_{\text{wall}} - u_{\text{inside}}
$$

Then the interior formulas work everywhere, with no special cases. Here's the function. The `slip` option is a frictionless wall, which we'll want later.

```python
def apply_walls(u, v, lid=1.0, slip=False):
    """Set wall-normal velocities to zero and fill the ghost layers."""
    u[0, :] = u[-1, :] = 0.0
    v[:, 0] = v[:, -1] = 0.0
    s = 1.0 if slip else -1.0            # slip: mirror; no-slip: average is zero
    u[:, 0] = s * u[:, 1]
    u[:, -1] = s * u[:, -2] + (0.0 if slip else 2 * lid)
    v[0, :] = s * v[1, :]
    v[-1, :] = s * v[-2, :]
```

With `n` cells per side, the arrays have these shapes, ghosts included:

| Array | Shape | Ghosts |
| :--- | :--- | :--- |
| `u` | `(n+1, n+2)` | One row below, one above |
| `v` | `(n+2, n+1)` | One column left, one right |
| `p` | `(n, n)` | None needed |

> [!NOTE]
> **Index order.** Here `u[i, j]` means $x$ first, then $y$. Plotting libraries assume the opposite, so plots use `u.T`. A mirrored or sideways picture nearly always means someone forgot this.

> **Try It Yourself (5 mins):** The lid moves at 1 and the first $u$ value below it is 0.7. What should the ghost value be? What does the code get for the velocity gradient at the lid, with $h = 1/64$?

---

### 18. The Engine: Predict, Solve, Correct

#### Step 1: Advection and Diffusion
We use the conservation form, with fluxes built from averages. To update $u$ on a vertical face, we need $u^2$ at the two neighboring cell centers and $uv$ at the two neighboring corners:

$$
\frac{\partial u}{\partial t} = -\frac{\partial (u^2)}{\partial x} - \frac{\partial (uv)}{\partial y} + \nu\nabla^2 u
$$

In NumPy, slicing does the whole grid at once:

```python
def momentum_rhs(u, v, h, nu):
    """Advection + diffusion for the interior u and v faces."""
    uc = 0.5 * (u[1:, 1:-1] + u[:-1, 1:-1])      # u at cell centers
    vc = 0.5 * (v[1:-1, 1:] + v[1:-1, :-1])      # v at cell centers
    uk = 0.5 * (u[:, 1:] + u[:, :-1])            # u at cell corners
    vk = 0.5 * (v[1:, :] + v[:-1, :])            # v at cell corners
    uv = uk * vk

    lap_u = (u[2:, 1:-1] + u[:-2, 1:-1] + u[1:-1, 2:] + u[1:-1, :-2]
             - 4 * u[1:-1, 1:-1]) / h**2
    lap_v = (v[2:, 1:-1] + v[:-2, 1:-1] + v[1:-1, 2:] + v[1:-1, :-2]
             - 4 * v[1:-1, 1:-1]) / h**2

    du = -(np.diff(uc**2, axis=0) + np.diff(uv[1:-1, :], axis=1)) / h + nu * lap_u
    dv = -(np.diff(uv[:, 1:-1], axis=0) + np.diff(vc**2, axis=1)) / h + nu * lap_v
    return du, dv
```

Take this slowly once and it stops being scary. `u[1:] - u[:-1]` is "each value minus its left neighbor", and `np.diff` is shorthand for it. The `uv` array at the corners is used by both equations, so momentum leaving one cell enters the next exactly.

#### Step 2: The Pressure Solve
On a uniform box with walls, the discrete Poisson equation has a gift for us. Cosine waves pass through it unchanged in shape, just multiplied by a number. So: transform the source to cosines, divide each by its number, transform back.

```python
def poisson_eigenvalues(nx, ny, h):
    """Eigenvalues of the 5-point Laplacian with zero-gradient walls."""
    kx = 2 * (np.cos(np.pi * np.arange(nx) / nx) - 1) / h**2
    ky = 2 * (np.cos(np.pi * np.arange(ny) / ny) - 1) / h**2
    lam = kx[:, None] + ky[None, :]
    lam[0, 0] = 1.0                      # placeholder; that mode is zeroed below
    return lam


def solve_poisson(rhs, lam):
    """Solve laplacian(p) = rhs exactly (to round-off) on the grid."""
    c = dctn(rhs, type=2)
    c /= lam
    c[0, 0] = 0.0                        # pressure is only known up to a constant
    return idctn(c, type=2)
```

Those `lam` values belong to the *discrete* five-point formula, not to the calculus version. That's essential. It means the answer cancels the *discrete* divergence to rounding error. And one mode is special. A constant pressure has no gradient, so the equation can't determine it, and we set it to zero.

> [!TIP]
> **No fast transform for your problem?** Swap in conjugate gradient or multigrid from Section 15. The rest of the solver doesn't notice.

#### Step 3: The Correction

```python
def divergence(u, v, h):
    return (np.diff(u[:, 1:-1], axis=0) + np.diff(v[1:-1, :], axis=1)) / h


def project(u, v, h, dt, lam):
    """Remove the divergence of (u, v) in place; return the pressure."""
    p = solve_poisson(divergence(u, v, h) / dt, lam)
    u[1:-1, 1:-1] -= dt * np.diff(p, axis=0) / h
    v[1:-1, 1:-1] -= dt * np.diff(p, axis=1) / h
    return p
```

That's the entire method. The main loop calls these in order, and stops when the velocity's rate of change falls below a tolerance:

```python
def solve_cavity(n, re, tol=1e-7, max_time=400.0, dt=None, verbose=False):
    """March to steady state. Returns u, v, p, h, steps."""
    h, nu = 1.0 / n, 1.0 / re
    dt = dt or stable_dt(h, nu)
    u = np.zeros((n + 1, n + 2))
    v = np.zeros((n + 2, n + 1))
    lam = poisson_eigenvalues(n, n, h)
    apply_walls(u, v)
    for step in range(1, int(max_time / dt) + 1):
        du, dv = momentum_rhs(u, v, h, nu)
        u[1:-1, 1:-1] += dt * du
        v[1:-1, 1:-1] += dt * dv
        p = project(u, v, h, dt, lam)
        apply_walls(u, v)
        if step % 200 == 0:
            if not np.isfinite(u).all():
                raise FloatingPointError(f"blew up at step {step}, t={step*dt:.3f}")
            if step > 200:
                change = np.abs(u - u_prev).max() / (200 * dt)
                if verbose:
                    print(f"  step {step:6d}  t={step*dt:7.2f}  du/dt={change:.2e}")
                if change < tol:
                    break
            u_prev = u.copy()
    return u, v, p, h, step
```

> [!NOTE]
> **About first-order time stepping.** Forward Euler is only first-order accurate in time. For the cavity it doesn't matter, because we only want the final steady state, where nothing changes in time. For the cylinder it will matter a great deal, and we'll upgrade.

> **Try It Yourself (10 mins):** Break it on purpose. In a scratch copy of `cavity.py`, comment out the call to `project`. Run `n=32, re=100` and print the largest divergence. What has gone wrong physically?

---

### 19. First Run: Sanity Before Glory

```bash
uv run --no-project --with numpy --with scipy python cavity.py 128 100
```

Before comparing with anyone's data, we check what we can check for free.

**Is mass conserved?** The 64 × 64 run in Section 2 printed `max |div u| = 1.6e-14`. That's rounding error. Every cell balances.

**Does the vortex behave as predicted?** To find its center we use the **streamfunction** $\psi$, defined so that $u = \partial\psi/\partial y$ and $v = -\partial\psi/\partial x$. Its contour lines are the streamlines, and its extreme point is the vortex center. Integrate $u$ upward from the floor and you have it:

```python
def streamfunction(u, h):
    """psi at cell corners, integrated up from the bottom wall (u = dpsi/dy)."""
    psi = np.zeros((u.shape[0], u.shape[1] - 1))
    psi[:, 1:] = np.cumsum(u[:, 1:-1], axis=1) * h
    return psi
```

![Two panels showing flow speed and streamlines in the cavity. At Reynolds number 100 the main vortex sits high and right of center. At 1000 it is near the middle and both bottom corners hold visible secondary vortices.](figures/fig06_cavity_flow.svg)

*Figure 3. Speed (brighter is faster) and streamlines on a 128 × 128 grid. The lid slides right along the top.*

Clockwise, check. Above center at $Re = 100$ and closer to the middle at 1000, check. The corner vortices we hoped for are there too, turning the other way.

| | $\psi_{\min}$ at Re = 100 | Vortex center | $\psi_{\min}$ at Re = 1000 | Vortex center |
| :--- | :--- | :--- | :--- | :--- |
| Ours, 128 × 128 | −0.103435 | (0.617, 0.734) | −0.117514 | (0.531, 0.563) |
| Ghia et al. (1982) | −0.103423 | (0.617, 0.734) | −0.117929 | (0.531, 0.563) |

That's encouraging. Matching one number can be luck, though. Let's do it properly.

> **Try It Yourself (10 mins):** Use `solve_cavity(64, 1)` and `solve_cavity(64, 10)`, then `streamfunction`, to locate the vortex center at very low Reynolds number. Compare its horizontal position with the $Re = 100$ case. What symmetry appears, and which term of Navier–Stokes is responsible for breaking it?

---

### 20. Judgment Day: The Ghia Benchmark

In 1982, Urmila Ghia, K. N. Ghia and C. T. Shin published tables of velocity along the cavity's two centerlines at Reynolds numbers from 100 to 10,000, computed on grids of up to 257 × 257 points with a multigrid method. It has been the standard first exam for incompressible solvers ever since.

The values are in `code/ghia.py`, with the citation. The script interpolates our solution to their points:

```bash
uv run --no-project --with numpy --with scipy python compare_ghia.py 100 128
```

```text
     y    u ours    u Ghia    diff  |     x    v ours    v Ghia    diff
0.0000   0.00000   0.00000  0.0000  | 0.0000   0.00000   0.00000  0.0000
0.0547  -0.03724  -0.03717 -0.0001  | 0.0625   0.09471   0.09233  0.0024
0.0625  -0.04198  -0.04192 -0.0001  | 0.0703   0.10347   0.10091  0.0026
0.0703  -0.04662  -0.04775  0.0011  | 0.0781   0.11162   0.10890  0.0027
0.1016  -0.06442  -0.06434 -0.0001  | 0.0938   0.12627   0.12317  0.0031
0.1719  -0.10169  -0.10150 -0.0002  | 0.1563   0.16460   0.16077  0.0038
0.2813  -0.15751  -0.15662 -0.0009  | 0.2266   0.17912   0.17507  0.0040
0.4531  -0.21367  -0.21090 -0.0028  | 0.2344   0.17932   0.17527  0.0041
0.5000  -0.20888  -0.20581 -0.0031  | 0.5000   0.05754   0.05454  0.0030
0.6172  -0.13873  -0.13641 -0.0023  | 0.8047  -0.25333  -0.24533 -0.0080
0.7344   0.00404   0.00332  0.0007  | 0.8594  -0.23366  -0.22445 -0.0092
0.8516   0.23626   0.23151  0.0047  | 0.9063  -0.17713  -0.16914 -0.0080
0.9531   0.69072   0.68717  0.0035  | 0.9453  -0.10857  -0.10313 -0.0054
0.9609   0.74020   0.73722  0.0030  | 0.9531  -0.09342  -0.08864 -0.0048
0.9688   0.79173   0.78871  0.0030  | 0.9609  -0.07800  -0.07391 -0.0041
0.9766   0.84359   0.84123  0.0024  | 0.9688  -0.06221  -0.05906 -0.0031
1.0000   1.00000   1.00000  0.0000  | 1.0000   0.00000   0.00000  0.0000
Re=100 n=128: max|du|=0.0047 rms(du)=0.0022  max|dv|=0.0092 rms(dv)=0.0047
```

![Two plots of centerline velocity. Solid and dashed lines from our solver run through the open circle and square markers of the Ghia data at Reynolds numbers 100 and 1000.](figures/fig07_ghia_comparison.svg)

*Figure 4. Our solver (lines) against Ghia, Ghia & Shin (markers).*

Every point is within 0.01 of the benchmark, on a lid speed of 1. Most people would stop here and celebrate. Priya refines the grid, expecting even better agreement.

#### The Plot Thickens

```text
Re=100 n=32: max|du|=0.0020 rms(du)=0.0012  max|dv|=0.0086 rms(dv)=0.0040
Re=100 n=64: max|du|=0.0038 rms(du)=0.0017  max|dv|=0.0091 rms(dv)=0.0045
Re=100 n=128: max|du|=0.0047 rms(du)=0.0022  max|dv|=0.0092 rms(dv)=0.0047
```

It gets *worse*. The coarsest grid agrees best!

Think it through. If our solver has a bug, refining converges to a wrong answer. If our solver is right, refining converges to the truth, and the difference that's left must be the *benchmark's* error. How could we tell? By asking a third party.

For $Re = 1000$, Olivier Botella and Roger Peyret published far more accurate values in 1998, from a spectral method. At matching points (flipped to our lid direction, and as tabulated in Lim and Sheen's comparison, arXiv:1502.04217):

| At Re = 1000 | Ghia et al. 1982 | Ours, 256 × 256 | Botella & Peyret 1998 |
| :--- | :--- | :--- | :--- |
| $u$ at $y = 0.5000$ | −0.06080 | −0.06198 | −0.06206 |
| $u$ at $y = 0.1719$ | −0.38289 | −0.38706 | −0.38857 |
| $v$ at $x = 0.5000$ | 0.02526 | 0.02581 | 0.02580 |
| $v$ at $x = 0.9063$ | −0.51550 | −0.52459 | −0.52644 |
| $v$ at $x = 0.9453$ | −0.39188 | −0.40902 | −0.41038 |

There's the verdict. Our grid isn't fine enough to nail every digit, but in every row we're closer to the high-accuracy result than to the 1982 one. The gap to Ghia near the right wall was mostly theirs.

That's no criticism of a paper that has trained four decades of CFD people. It was a superb result on 1982 hardware. It's a lesson in what a comparison means:

- **Agreement within the benchmark's own error is all you can ask.** Chasing a perfect match with imperfect data makes your work worse.
- **A coarse grid can agree by luck,** when two errors cancel. One grid proves nothing.
- **Look at trends under refinement,** not just at one difference.

> [!CAUTION]
> **Check transcriptions too.** The Ghia tables have been retyped thousands of times. Copies in circulation include a value at $Re = 3200$, −0.86636, that's plainly out of line with its neighbors (−0.086636 fits the curve). When one point sticks out, suspect the data as well as the code.

> **Try It Yourself (10 mins):** Run `compare_ghia.py 1000 64 128`. Which velocity component agrees better at 128? Where would you put extra cells if the grid didn't have to be uniform?

---

### 21. How Wrong Are We? Grid Convergence and GCI

Usually there's no benchmark. You need an error estimate from your own results alone. The tool is a **grid-convergence study**, and every serious CFD report has one.

#### The Idea
If a scheme has order $p$, the answer on a grid of spacing $h$ is roughly

$$
f(h) \approx f_{\text{exact}} + A\,h^p
$$

Three unknowns: $f_{\text{exact}}$, $A$ and $p$. So run three grids and solve for all three. With a refinement ratio $r$ (we'll use 2) and results $f_1$ (fine), $f_2$ (medium) and $f_3$ (coarse):

$$
p = \frac{\ln\left[(f_3 - f_2)/(f_2 - f_1)\right]}{\ln r},
\qquad
f_{\text{exact}} \approx f_1 + \frac{f_1 - f_2}{r^p - 1}
$$

The second formula is **Richardson extrapolation**. (Yes, the same Richardson who forecast the weather by hand.) It gives an estimate of the answer on an infinitely fine grid.

#### Worked by Hand
Take $u$ at the cavity's center, $Re = 100$, from three real runs:

| Grid | $u$ at center |
| :--- | :--- |
| 32 × 32 ($f_3$) | −0.204650 |
| 64 × 64 ($f_2$) | −0.208040 |
| 128 × 128 ($f_1$) | −0.208875 |

The differences are $f_3 - f_2 = 0.003390$ and $f_2 - f_1 = 0.000835$. Their ratio is 4.06, so

$$
p = \frac{\ln 4.06}{\ln 2} = 2.02
$$

We designed a second-order scheme and we *measured* second order. That's strong evidence the code does what we think. Now extrapolate:

$$
f_{\text{exact}} \approx -0.208875 + \frac{-0.000835}{2^{2.02} - 1} = -0.20915
$$

#### The Grid Convergence Index
Patrick Roache proposed turning that into a standard error band, the **Grid Convergence Index (GCI)**:

$$
GCI_{\text{fine}} = F_s\,\frac{\left|(f_2 - f_1)/f_1\right|}{r^p - 1}
$$

$F_s$ is a safety factor: **1.25** if you ran three or more grids, **3** if you only ran two and had to assume $p$. For us:

$$
GCI_{\text{fine}} = 1.25 \times \frac{0.000835/0.208875}{3.06} = 0.0016 = 0.16\%
$$

So the report reads "$u = -0.2089$ with a numerical uncertainty of about 0.16%". The code is short:

```python
def gci(fine, medium, coarse, r=2.0, safety=1.25):
    """Three solutions on grids refined by a constant ratio r."""
    e21, e32 = medium - fine, coarse - medium
    if e21 == 0 or e32 / e21 <= 0:
        raise ValueError("not converging monotonically; GCI does not apply")
    p = math.log(e32 / e21) / math.log(r)
    extrapolated = fine + (fine - medium) / (r**p - 1)
    g21 = safety * abs(e21 / fine) / (r**p - 1)
    g32 = safety * abs(e32 / medium) / (r**p - 1)
    return {"p": p, "extrapolated": extrapolated, "gci_fine": g21,
            "gci_medium": g32, "asymptotic": g32 / (r**p * g21)}
```

It reproduces NASA's published tutorial example (an inlet's pressure recovery: $p = 1.786$, extrapolated value 0.97130, GCI 0.103%), which is how we know the function itself is right. Test your tools too.

#### The Whole Study

```bash
uv run --no-project --with numpy --with scipy python grid_study.py 100 32 64 128
```

```text
Re=100, GCI from the finest three grids
quantity               fine  order p    extrap.  GCI fine  asympt.
u at center       -0.208875     2.02  -0.209149    0.164%    1.004
v at center        0.057543     2.68   0.057538    0.010%    1.000
min u on x=0.5    -0.213739     2.02  -0.214044    0.178%    1.004
min v on y=0.5    -0.253614     2.10  -0.253800    0.092%    1.002
psi at center     -0.066480     2.10  -0.066546    0.124%    1.003
```

![Left: the center velocity approaching the extrapolated value, marked with a star, as cells shrink. Right: the error estimate falling along a line parallel to a dashed slope-2 reference.](figures/fig08_grid_convergence.svg)

*Figure 5. Left, the answer converging. Right, the error on logarithmic axes, parallel to the slope-2 line.*

The last column checks the assumption. It compares the two GCI values, and close to 1 means you're in the **asymptotic range**, where the simple formula applies.

One row deserves suspicion: $v$ at the center claims order 2.68 from a second-order scheme. The differences there are tiny (0.000163 and 0.000025), so lower-order leftovers muddy the estimate. **When measured order beats the theory, don't believe it.** The usual conservative choice is to cap $p$ at the theoretical value, which gives a larger, more honest error band.

At $Re = 1000$ with grids of 64, 128 and 256, the same script measures orders between 1.80 and 1.89 and extrapolates to $u = -0.06207$ at the center. Botella and Peyret's value is −0.06206. Three modest grids and some algebra got within 0.03% of a spectral benchmark.

> [!IMPORTANT]
> **What the GCI doesn't cover.** It estimates *discretization* error only. If the turbulence model, the geometry or the inflow is wrong, a beautiful GCI just tells you how precisely you computed the wrong thing.

> **Try It Yourself (15 mins):** Three grids with $r = 2$ gave drag coefficients of 0.3360 (coarse), 0.3240 (medium) and 0.3200 (fine). By hand, find $p$, the extrapolated value and the fine-grid GCI. Is it safe to quote a drag difference of 1% between two designs on this fine grid?

---

### 22. From Box to Cylinder

The cavity is steady, closed and polite. Time for a flow that isn't. Put a round cylinder in a stream at $Re = 100$ (based on its diameter $D$), and vortices peel off alternate sides in a beautiful repeating pattern, the **Kármán vortex street**. It sets power lines humming and shakes chimneys. Below a Reynolds number of roughly 47 the wake is steady; above it, the shedding starts by itself.

Priya reuses the cavity engine and changes four things, all in `code/cylinder.py`.

#### Change 1: An Open Domain
Fluid enters on the left at speed 1. The top and bottom are slip walls, so they guide the flow without friction. On the right, fluid has to *leave*, and an outflow must let vortices exit without bouncing back. A common choice is **convective outflow**, which just carries whatever arrives straight out:

$$
\frac{\partial u}{\partial t} + U\frac{\partial u}{\partial x} = 0 \quad\text{at the outlet}
$$

Then we rescale it slightly so that the mass leaving equals the mass entering. Skip that and the pressure equation has no solution.

#### Change 2: A Round Thing in a Square Grid
Our cells are squares and the cylinder isn't. Fitting the mesh to the curve is the high-quality option. We'll take the simple one, an **immersed boundary**: keep the square grid, and force the velocity to zero inside the solid at every step.

```python
def solid_fraction(x, y, xc, yc, h, radius=0.5):
    """0 in fluid, 1 in solid, a linear ramp one cell wide at the surface."""
    r = np.hypot(x[:, None] - xc, y[None, :] - yc)
    return np.clip(0.5 - (r - radius) / h, 0.0, 1.0)
```

Cells the surface cuts through are partly solid, so they're partly blocked. And there's a lovely bonus. The momentum we remove to stop the fluid is exactly the force the cylinder exerts on it. Add it up and you have drag and lift, with no surface integrals.

#### Change 3: Better Time Stepping
This is the one that would have sunk us. For advection, forward Euler's leading error acts like *negative* viscosity of size $\tfrac12u^2\Delta t$. The run below uses $\Delta t = 0.0133$, so at $u = 1$ that's about 0.0067. Our real viscosity is 0.01. We'd be erasing two-thirds of it, and running at some other Reynolds number without knowing.

**Adams–Bashforth 2** uses the current and previous right-hand sides to cancel that term:

$$
\mathbf{u}^* = \mathbf{u}^n + \Delta t\left(\tfrac32\mathbf{R}^n - \tfrac12\mathbf{R}^{n-1}\right)
$$

It costs one extra saved array.

#### Change 4: A Nudge
The setup is perfectly symmetric, and so is the solver. Left alone, it might sit on the unstable symmetric solution for ages until rounding error tips it over. A small one-sided puff at the start gets things going. It affects *when* shedding starts, not its final frequency.

> **Try It Yourself (5 mins):** Our base case has 20 cells per diameter, a domain 30 diameters long and 20 tall. How many cells is that? How much memory do $u$, $v$ and $p$ take at 8 bytes each? How many cells would a 3D version need, 10 diameters deep?

---

### 23. Vortex Shedding and the Strouhal Number

```bash
uv run --no-project --with numpy --with scipy python cylinder.py --cells 20
```

A couple of minutes later:

![Top: vorticity behind the cylinder, with alternating vortices outlined by solid and dashed contours drifting downstream. Bottom: drag settling to about 1.4 while lift oscillates steadily about zero.](figures/fig10_vortex_street.svg)

*Figure 6. Top: vorticity (local spin). Solid outlines turn counterclockwise, dashed ones clockwise. Bottom: the force history.*

There it is, a vortex street from about a hundred lines of Python. But pretty isn't proof. The lift signal crosses zero once per cycle going up, so we time those crossings over 13 cycles, after the start-up transient is gone:

```text
Re=100 cells/D=20 H=20D xc=8D cfl=0.4: St=0.1717 (13 cycles, scatter 0.00%)  Cd=1.419  Cl amplitude=0.329
```

#### How Does It Compare?
Published values for $Re = 100$ cluster tightly. Tables collected by Constant and colleagues (arXiv:1609.04364) and Parvar and colleagues (arXiv:2303.09262) list Strouhal numbers of 0.164 to 0.168, including Williamson's and Norberg's 0.164, and mean drag coefficients from about 1.31 to 1.40.

We got 0.172 and 1.42. Close, and about 4% high in frequency. *Is that good enough?* Wrong question. The right one is *why*, because 4% with a known cause is a result, and 4% without one is a loose end.

#### Detective Work
Priya lists the suspects and changes one thing at a time. These are all real runs of the same script. "Inlet" is the distance from the inflow to the cylinder, and "width" is the distance between the slip walls.

| Cells per D | Inlet | Width | CFL | St | Mean $C_d$ | What it tests |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| 10 | 8D | 20D | 0.4 | 0.1704 | 1.405 | Coarser grid |
| **20** | **8D** | **20D** | **0.4** | **0.1717** | **1.419** | **Base case** |
| 40 | 8D | 20D | 0.4 | 0.1720 | 1.414 | Finer grid |
| 20 | 8D | 20D | 0.1 | 0.1712 | 1.366 | Smaller time step |
| 20 | 8D | 10D | 0.4 | 0.1772 | 1.477 | Narrower domain |
| 20 | 8D | 40D | 0.4 | 0.1710 | 1.413 | Wider domain |
| 20 | 20D | 20D | 0.4 | 0.1690 | 1.386 | Inlet farther away |
| 20 | 20D | 40D | 0.4 | **0.1668** | **1.361** | Farther *and* wider |

Read it like a detective:

- **The grid is innocent.** Going from 20 to 40 cells per diameter moved St by 0.2%. More cells would have cost a fortune and fixed nothing.
- **The time step matters for drag, hardly at all for frequency.** Our simple forcing leaves a little slip at the surface that shrinks with the time step.
- **The boundaries did it.** The inlet pins the velocity to exactly 1 only eight diameters upstream, where a real stream would already be slowing and parting. Fluid gets forced past the cylinder faster than it should. Slip walls that are too close do the same, an effect called **blockage**.

With room to breathe, St drops to 0.167, inside the published range, with drag inside its range too.

> [!IMPORTANT]
> **The most expensive habit in CFD is refining the mesh when the mesh isn't the problem.** Test the domain size, the time step and the boundary conditions as deliberately as you test the grid.

#### Other Reynolds Numbers
The same base setup gives a trend:

| Re | 60 | 80 | 100 | 150 | 200 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| St (base case) | 0.144 | 0.160 | 0.172 | 0.190 | 0.201 |

It rises with $Re$, as it should, heading for the plateau near 0.2 that we used for the car antenna. Expect these to run a few percent high for the reason we just found. And don't push much further. Somewhere below $Re = 200$, a real cylinder's wake turns three-dimensional, and a 2D simulation can't.

> **Try It Yourself (20 mins):** Run `--cells 10` with `--height 8` and `--height 20`. How much does St change? A 1.5 m wide wind tunnel tests a 15 cm cylinder: what's its blockage ratio (diameter over width), and would you trust the raw frequency?

---

### 24. The Same Cavity in OpenFOAM

Writing a solver teaches you how it works. For real shapes in 3D with turbulence, you'll use someone else's. **OpenFOAM** is the leading free one, and the cavity is its traditional first case.

> [!NOTE]
> **Not run here.** The files in this section are in `code/openfoam-cavity/`. They follow the syntax of the cavity tutorial that ships with OpenFOAM v2606, but OpenFOAM wasn't installed on the machine used to write this guide, so *this case hasn't been executed*. Everything else in Part 3 was. If something doesn't run for you, please open an issue.

#### First, Which OpenFOAM?
There are two main lines, which split years ago and have drifted apart. Mixing up their tutorials is a classic beginner's headache.

| | OpenCFD line | Foundation line |
| :--- | :--- | :--- |
| **Website** | openfoam.com | openfoam.org |
| **Version names** | Dates: v2606 is June 2026 | Plain numbers: 14 |
| **Releases** | Every June and December | Roughly yearly |
| **Recent versions** | v2606; v2612 was tagged in its repository on 16 December 2026 | 14, released 14 July 2026 |
| **Style of running** | Many separate solvers (`icoFoam`, `simpleFoam`, …) | One program, `foamRun`, with solver modules |

Both are free under the GPL. Both run natively on Linux. The Foundation's download page sends Windows users to WSL and Mac users to an Ubuntu virtual machine through Multipass. Pick one line, and make sure every tutorial you follow matches it.

#### A Case Is a Folder
OpenFOAM has no main window. A simulation is a directory of text files, which is odd for a day and wonderful afterward, since you can put it in Git.

```text
openfoam-cavity/
├── 0/                       starting values and boundary conditions
│   ├── U                    velocity
│   └── p                    pressure (divided by density here)
├── constant/
│   └── transportProperties  viscosity
└── system/
    ├── blockMeshDict        the mesh
    ├── controlDict          time step, end time, output
    ├── fvSchemes            discretization choices (Part 2!)
    └── fvSolution           linear solvers and PISO settings
```

Here's the velocity file, minus its header. You can already read it:

```cpp
dimensions      [0 1 -1 0 0 0 0];       // meters^1 seconds^-1
internalField   uniform (0 0 0);

boundaryField
{
    lid          { type fixedValue; value uniform (1 0 0); }
    walls        { type noSlip; }
    frontAndBack { type empty; }        // this is how OpenFOAM does 2D
}
```

And the numerics, which would have been gibberish before Part 2:

```cpp
ddtSchemes           { default Euler; }
gradSchemes          { default Gauss linear; }
divSchemes           { default none; div(phi,U) Gauss linear; }
laplacianSchemes     { default Gauss linear orthogonal; }
interpolationSchemes { default linear; }
snGradSchemes        { default orthogonal; }
```

"Gauss linear" means finite volume with centered interpolation. First-order upwinding would be `Gauss upwind`, and a limited scheme `Gauss limitedLinearV 1`. `fvSolution` asks for conjugate gradient on pressure and two PISO corrections.

#### Run It

```bash
cd openfoam-cavity
blockMesh                         # build the mesh
checkMesh                         # always, always check it
icoFoam > log.icoFoam             # solve
python3 ../compare_openfoam.py postProcessing/centerline
paraFoam                          # look at it in ParaView
```

The time step is 0.005 on 128 cells, so the Courant number at the lid is $1 \times 0.005 \times 128 = 0.64$. Good for PISO.

#### On the Foundation Line
There, the viscosity file is called `physicalProperties`. The modern route is `foamRun` with `solver incompressibleFluid;` in `controlDict`, a `momentumTransport` file saying `simulationType laminar;`, and a `PIMPLE` block instead of `PISO` in `fvSolution`. The old `icoFoam` still sits in that version's "legacy" folder. Compare with the `incompressibleFluid/cylinder` tutorial in your own installation, since names change between versions.

> **Try It Yourself (30 mins):** If you have OpenFOAM, run the case and compare its worst mismatch against Ghia with ours (0.0047 for $u$). If you don't, open `fvSchemes` and `fvSolution` and match each entry with the section of this guide that explains it.

## Part 4: Real Flows

### 25. Turbulence: Eddies All the Way Down

Stir cream into coffee. One big swirl breaks into smaller swirls, which break into smaller ones, until the cream is simply mixed. That's the **energy cascade**. Big eddies take energy from the main flow and hand it down to smaller and smaller ones, until eddies are so small that viscosity turns their motion into heat.

![A schematic curve of energy against wavenumber with a dashed slope of minus five-thirds. Bars underneath show that DNS computes every scale, LES computes the large ones and models the rest, and RANS models everything.](figures/fig04_energy_spectrum.svg)

*Figure 7. The energy cascade, sketched. Big eddies are on the left and small ones on the right. What differs between methods is where computing stops and modeling begins.*

In the middle of the range, Andrey Kolmogorov argued in 1941, eddies have forgotten both how they were made and how they'll die, and the energy follows a $-5/3$ power law. It's one of the best-supported results in turbulence.

#### Why You Can't Just Compute It
The smallest eddies have the **Kolmogorov length** $\eta = (\nu^3/\varepsilon)^{1/4}$, where $\varepsilon$ is the rate at which energy is dissipated. Compared with the biggest eddies of size $L$, the ratio grows as $L/\eta \sim Re^{3/4}$. You need cells that small in all three directions, so the cell count goes as

$$
N \sim \left(Re^{3/4}\right)^3 = Re^{9/4}
$$

For $Re = 10^4$ that's around a billion. For $Re = 10^6$ it's around $3\times10^{13}$, *per time step*, and finer cells need smaller steps too. (Here $Re$ is based on the large eddies, so it's lower than a car's overall number, but it's hopeless all the same.)

#### Three Strategies

| | What's computed | What's modeled | Cost | Typical use |
| :--- | :--- | :--- | :--- | :--- |
| **DNS**, direct numerical simulation | Everything | Nothing | Astronomical | Fundamental research |
| **LES**, large-eddy simulation | Big eddies, moving in time, in 3D | Eddies smaller than the cells | High | Noise, separation, combustion, wind around buildings |
| **RANS**, Reynolds-averaged Navier–Stokes | Only the average flow | *All* turbulence | Affordable | Most day-to-day engineering |

How big does DNS get? In a project described by Oak Ridge National Laboratory in February 2026, P. K. Yeung's team at Georgia Tech simulated turbulence in a periodic cube with up to 32,768 points along each side, over 35 trillion in all, on the Frontier supercomputer. That's a box of idealized turbulence. No car in it.

**Hybrids** split the difference. Detached-eddy simulation (DES and its improved versions) uses RANS near walls, where LES would need absurdly fine cells, and LES farther out. **Wall-modeled LES** also swaps the near-wall cells for a model.

> [!CAUTION]
> **LES on a coarse mesh isn't "better than RANS."** LES assumes you resolve most of the turbulent energy (80% is a common target) in 3D, with small time steps, over enough time to collect statistics. An under-resolved LES can be worse than a decent RANS at many times the cost, and it looks *more* convincing.

> **Try It Yourself (5 mins):** Using $N \sim Re^{9/4}$, by what factor does the DNS cell count grow when $Re$ doubles? If the time step also shrinks like $Re^{-3/4}$, what happens to total cost? How long until a supercomputer that doubles in speed every two years can handle 10 times the Reynolds number?

---

### 26. RANS Models: k-ε, k-ω and SST

#### Averaging Creates a Hole
Split the velocity into an average and a fluctuation, $u = \bar u + u'$, and average the Navier–Stokes equations. The linear terms behave. The nonlinear one leaves debris: averages of products such as $\overline{u'v'}$, which don't vanish. Physically, these **Reynolds stresses** are momentum carried around by eddies.

We now have more unknowns than equations. That's the **closure problem**, and every RANS model is an educated guess to fill the hole. Not a law of nature. A calibrated guess.

#### The Boussinesq Trick: Turbulence as Extra Viscosity
Eddies mix momentum, and so does viscosity. So most models pretend turbulence is just more viscosity, called the **eddy viscosity** $\nu_t$. It isn't a property of the fluid. It varies from place to place, and it's often hundreds of times larger than $\nu$. The model's job is to estimate it, usually from two quantities that travel with the flow:

- $k$, the **turbulent kinetic energy**: how vigorous the eddies are.
- $\varepsilon$, the **dissipation rate**, or $\omega$, the **specific dissipation rate** (roughly $\varepsilon/k$): how fast they die.

$$
\nu_t = C_\mu\frac{k^2}{\varepsilon}
\qquad\text{or}\qquad
\nu_t = \frac{k}{\omega},
\qquad C_\mu = 0.09
$$

#### The Models You'll Meet

| Model | Good at | Weak at |
| :--- | :--- | :--- |
| **Spalart–Allmaras** (one equation) | Attached aerospace boundary layers; cheap, robust | Free jets, big separation |
| **Standard k-ε** | Fully turbulent flow away from walls; mixing, HVAC | Separation, adverse pressure gradients, near-wall flow without help |
| **Realizable / RNG k-ε** | Improved k-ε for many jets and recirculating flows | Still leans on wall treatment |
| **k-ω** (Wilcox) | Near walls, no special damping needed | Sensitive to the free-stream value of $\omega$ |
| **k-ω SST** (Menter, 1994) | General external aero, mild separation | Massive separation; stagnation regions may overproduce turbulence |
| **Reynolds stress models** | Swirl, strong curvature, corner flows | Stiffer, costlier, harder to converge |

**SST** means shear stress transport. It blends k-ω near walls with k-ε farther out, and limits the eddy viscosity where boundary layers are close to separating. It's a sensible default when you have no better information.

```mermaid
flowchart TD
  A{"Turbulent?"} -->|"no"| B["Laminar solver"]
  A -->|"yes"| C{"Need the eddies themselves?"}
  C -->|"no"| D["RANS: k-omega SST near walls, k-epsilon for free mixing"]
  C -->|"yes"| G{"Can you afford fine 3D cells?"}
  G -->|"yes"| I["LES"]
  G -->|"not at walls"| H["DES or wall-modeled LES"]
  G -->|"no"| J["Unsteady RANS, and say so"]
```

#### Worked Example: Turbulence at the Inlet
The solver will ask for $k$ and $\omega$ at the inflow. Nobody measures those, so estimate them from the **turbulence intensity** $I$ (fluctuation over mean speed) and a length scale $\ell$. For $U = 30$ m/s, $I = 5\%$, $\ell = 0.01$ m:

$$
\begin{aligned}
k &= \tfrac32 (UI)^2 = 1.5 \times (1.5)^2 = 3.4\ \text{m}^2/\text{s}^2 \\
\omega &= \frac{\sqrt{k}}{C_\mu^{1/4}\,\ell} = \frac{1.837}{0.548 \times 0.01} = 335\ \text{s}^{-1} \\
\nu_t &= k/\omega = 0.010\ \text{m}^2/\text{s}
\end{aligned}
$$

That's about 670 times the viscosity of air. Plausible inside a duct downstream of a fan. For a car in still air it would be far too much. Always compute $\nu_t/\nu$ as a sanity check.

> [!TIP]
> **Changing the model until the answer matches the experiment isn't validation.** It's curve fitting with extra steps. Choose the model for a reason, before you see the answer, and report how much the answer changes with a second reasonable model. That spread is a crude but honest measure of model uncertainty.

> **Try It Yourself (10 mins):** Redo the inlet estimate for a low-turbulence wind tunnel: $U = 30$ m/s, $I = 0.1\%$, $\ell = 0.01$ m. What's $\nu_t/\nu$? Then find $\varepsilon$ for the original 5% case from $\varepsilon = C_\mu k\omega$.

---

### 27. y+ and the First Cell

If one number separates people who've been burned from people who haven't, it's **y-plus**.

#### Wall Units
Near a wall, the natural ruler isn't meters. It's built from the wall's shear stress $\tau_w$ and the viscosity. Define the **friction velocity** and the dimensionless distance and speed:

$$
u_\tau = \sqrt{\tau_w/\rho},
\qquad
y^+ = \frac{u_\tau\,y}{\nu},
\qquad
u^+ = \frac{u}{u_\tau}
$$

Measured this way, turbulent boundary layers on pipes, plates and ship hulls nearly collapse onto a single curve, the **law of the wall**:

![Velocity against wall distance in wall units on a logarithmic axis. The dashed curve u-plus equals y-plus holds in the viscous sublayer, the dash-dot log law holds beyond about 30, and a solid blended curve joins them through the buffer layer.](figures/fig01_law_of_the_wall.svg)

*Figure 8. The law of the wall. The steepest part of the profile lives in the first few units of y+.*

- **Viscous sublayer,** $y^+ < 5$: viscosity rules and $u^+ = y^+$.
- **Buffer layer,** 5 to 30: neither formula works.
- **Log layer,** from about 30 up to the outer part of the boundary layer: $u^+ = \frac{1}{0.41}\ln y^+ + 5$.

#### Two Honest Strategies
1. **Resolve the wall.** Put the first point at $y^+ \approx 1$ and stack thin layers above it. You need this for separation, heat transfer and friction drag you'd stake your name on.
2. **Use wall functions.** Put the first point in the log layer, roughly $y^+$ of 30 to 300, and let a formula bridge the gap. It's far cheaper, and it assumes that the boundary layer is a healthy, textbook one.

The buffer layer is the place to avoid. Many codes offer blended "automatic" wall treatment that softens the penalty, which is a safety net, not a target.

#### Worked Example: How Thin Is the First Cell?
Air at 20 °C ($\nu = 1.51\times10^{-5}$ m²/s) at 30 m/s, one meter back along a flat surface. We need $u_\tau$ before we've run anything, so borrow a flat-plate estimate for friction:

$$
\begin{aligned}
Re_x &= \frac{30 \times 1}{1.51\times10^{-5}} = 1.99\times10^6 \\
c_f &\approx \frac{0.026}{Re_x^{1/7}} = \frac{0.026}{7.94} = 0.00328 \\
u_\tau &= U\sqrt{c_f/2} = 30\sqrt{0.00164} = 1.21\ \text{m/s} \\
y &= \frac{y^+\,\nu}{u_\tau} = \frac{1 \times 1.51\times10^{-5}}{1.21} = 12.4\ \mu\text{m}
\end{aligned}
$$

Twelve *micrometers*, a fraction of the width of a human hair, on something a meter long.

> [!CAUTION]
> **Factor-of-two trap.** That $y$ is the distance to the first *calculation point*. In a cell-centered code, the point is in the middle of the cell, so the cell is **twice** as tall, 25 µm. Check whether your mesher asks for cell height and whether your solver stores values at centers or nodes.

The script `code/yplus.py` also estimates the boundary-layer thickness ($\delta \approx 0.37x/Re_x^{1/5}$) and how many layers fill it if each is 20% thicker than the last:

```text
Air at 20 C, nu = 1.51e-5 m^2/s, U = 30 m/s, x = 1 m, growth 1.2
y+=  1: Re_x=1.99e+06 cf=0.00328 u_tau=1.214 m/s y=12.4 um  cell height=24.9 um  delta=20.4 mm  layers=28
y+= 50: Re_x=1.99e+06 cf=0.00328 u_tau=1.214 m/s y=621.9 um  cell height=1243.8 um  delta=20.4 mm  layers=8
```

Twenty-eight layers versus eight. That's the price of resolving the wall. And it's only an *estimate*. After the run, plot the actual $y^+$ over the whole surface and fix the mesh where it's wrong.

> **Try It Yourself (10 mins):** Repeat for water ($\nu = 1.0\times10^{-6}$ m²/s) at 2 m/s, 0.5 m from the leading edge, for $y^+ = 1$. Find $u_\tau$, the distance $y$ and the cell height.

---

### 28. Boundary Conditions: Telling the Edge of the World What to Do

Your domain has to end somewhere, and at each edge you must say what happens. The equations inside are the same for every flow on Earth. The **boundary conditions** are what make it *your* flow. They're also behind a large share of wrong answers, as the cylinder's inlet just showed us.

| Boundary | What you usually fix | What floats | Watch out for |
| :--- | :--- | :--- | :--- |
| **Velocity inlet** | Velocity, temperature, turbulence | Pressure | Too close to the object |
| **Pressure outlet** | Pressure | Velocity | Fluid coming back *in* |
| **Mass-flow inlet** | Total flow rate | Velocity profile, pressure | Compressible flows |
| **No-slip wall** | Velocity = wall velocity | Pressure, stress | Moving walls, such as a road under a car |
| **Slip wall / symmetry** | Zero flow through, zero shear | Everything else | Symmetric geometry doesn't guarantee symmetric flow |
| **Periodic** | Left edge = right edge | Everything | The gap must hold whole repeating units |
| **Far field** | Free-stream state | Waves leaving | Needs real distance |

For ordinary subsonic, incompressible flow, a reliable pairing is **velocity at the inlet, pressure at the outlet**. Fixing velocity at both ends over-constrains the problem, and any mismatch in flow rate makes it unsolvable. For supersonic flow the rules change, since information can't travel upstream. Everything is specified at the inlet and nothing at the outlet.

#### How Far Away Is Far Enough?
As *starting points* for external flow, people often use 5 to 10 body lengths upstream and 10 to 20 downstream, with the blocked fraction of the cross-section kept under a few percent. You've seen that this may not be enough. A distance measured in chord lengths for a lifting wing is often far greater. The only real answer is to move the boundary and see whether your number moves.

#### Backflow
"Reversed flow at outlet" is a warning you'll meet. A vortex is straddling your outlet, and the solver has to invent the properties of fluid coming in from outside. If it goes away as the run converges, fine. If it stays, move the outlet downstream until the flow is leaving tidily.

> [!TIP]
> **Draw the box first.** Before opening any software, sketch the domain on paper, label every edge with its condition and its number, and write why. If you can't justify an edge, you've found your first problem for free.

> **Try It Yourself (10 mins):** Sketch the domain for a van driving at 25 m/s through still air, seen from the van. What condition belongs on the road surface? Why would a stationary no-slip road be wrong, and what would it do to the flow under the van?

---

### 29. Meshing: Where the Hours Go

Ask working CFD engineers where their week went and many will say "the mesh". It deserves the attention. A mesh decides what your simulation is *able* to see.

![Three small meshes: a regular grid of squares, an irregular mesh of triangles, and thin stacked rectangles next to a wall with triangles above.](figures/fig05_mesh_types.svg)

*Figure 9. Three building styles. Real meshes often combine all of them.*

#### The Families

| Type | Strengths | Weaknesses |
| :--- | :--- | :--- |
| **Structured** (neat rows of quads or hexes) | Accurate, fast, few cells; aligns with the flow | Painful around complex shapes |
| **Unstructured tets/triangles** | Fills nearly any shape automatically | More cells and more numerical diffusion for the same accuracy |
| **Polyhedral** | Many neighbors per cell, good gradients, quick convergence | Heavier per cell |
| **Cut-cell / hex-dominant** | Automatic, mostly perfect cubes | Awkward slivers at surfaces |
| **Inflation (prism) layers** | Thin across the boundary layer, long along it | Can collapse in tight corners |

The default for a real product is **inflation layers on the walls, with something automatic filling the rest**.

#### Where to Put Cells
Cells belong where the solution *changes quickly*: boundary layers, wakes, shear layers, shocks, sharp edges and small gaps. They're wasted where nothing happens. A neighbor should be similar in size, so grow cells gradually. A growth ratio of about 1.2 near walls is a common choice.

And think about direction. Along a flat wall, velocity changes far faster across the layer than along it, often by a factor of hundreds or more. So a pancake of a cell, 100 times longer than it is tall, is *good* there. The same pancake in a swirling wake is terrible.

#### Quality Metrics

| Metric | What it measures | A reasonable goal |
| :--- | :--- | :--- |
| **Non-orthogonality** | Angle between the line joining two cell centers and the face's normal | Under about 65–70° |
| **Skewness** | How far that line misses the middle of the face, or how squashed a cell is. Definitions differ by tool! | Low; hunt down the worst few |
| **Aspect ratio** | Longest side over shortest | Near 1 in the free flow, high allowed in boundary layers |
| **Growth rate** | Size ratio between neighbors | Up to about 1.2–1.3 |
| **Volume / Jacobian** | Is the cell inside out? | Must be positive. No exceptions |

Two warnings. First, the *worst* cell matters more than the average, since a single bad one can kill a run. Second, a mesh can pass every quality check and still be useless because it's too coarse in the wake. Quality metrics know geometry. They know nothing about your flow.

#### Worked Example: Budget Before You Build
A 4 m car needs 20 million cells or so to be interesting. If you halve the cell size everywhere in 3D, you get $2^3 = 8$ times the cells, 160 million. With a time step limited by CFL, you also need twice the steps, so 16 times the work. That's why the three grids of a convergence study often use a ratio nearer 1.3 than 2. (Roache's formulas work for any constant $r$, and 1.3 is a commonly recommended minimum.)

> [!TIP]
> **Clean the geometry first.** CAD models arrive with bolts, logos, hairline gaps and overlapping surfaces. Remove anything too small to matter, close the gaps, and decide deliberately what you removed. An hour here saves a day of mesh failures.

> **Try It Yourself (10 mins):** A stack of inflation layers starts at 25 µm and grows by 1.2 each time. How tall is the 28th layer, and how tall is the whole stack? (Geometric series: total = first × $(r^n - 1)/(r - 1)$.) Would a 1 mm cell sit comfortably on top?

---

### 30. Adding Heat

Lots of CFD is really about temperature: keeping chips alive, rooms comfortable and turbine blades solid.

#### Three Ways Heat Moves
**Conduction** spreads it through a material. **Convection** is fluid carrying it along. **Radiation** crosses empty space as light, and it matters more than people expect: at modest temperatures with only natural airflow, it can rival convection. Leave it out by decision, not by accident.

#### Forced and Natural Convection
In **forced convection**, a fan or pump drives the flow. If properties hardly change with temperature, solve the flow first and then drop temperature into it as a passenger, using the energy equation of Section 7.

In **natural convection**, hot fluid rises and *makes* the flow, so the two must be solved together. For small temperature differences, the **Boussinesq approximation** treats density as constant everywhere except in the gravity term:

$$
\rho \approx \rho_0\left[1 - \beta\,(T - T_0)\right]
$$

where $\beta$ is the thermal expansion coefficient, about $1/T$ in kelvin for a gas. (Same Boussinesq as the eddy viscosity, unrelated idea.) The key dimensionless group is the **Rayleigh number**, which plays the role Reynolds does for forced flow.

#### Worked Example: Checking a Heat-Transfer Result
Suppose a simulation says that a small plate in a 5 m/s breeze loses 550 W/m² at a point 10 cm from its front edge, with the surface 40 K hotter than the air. Believable? For laminar flow on a flat plate of uniform temperature:

$$
Nu_x = 0.332\,Re_x^{1/2}\,Pr^{1/3}
$$

From Section 3, $Re_x \approx 33{,}000$, and air has $Pr \approx 0.71$ and $k \approx 0.026$ W/(m·K):

$$
\begin{aligned}
Nu_x &= 0.332 \times 182 \times 0.892 = 53.9 \\
h &= Nu_x\,k/x = 53.9 \times 0.026/0.1 = 14\ \text{W/(m}^2\text{K)} \\
q &= h\,\Delta T = 14 \times 40 = 560\ \text{W/m}^2
\end{aligned}
$$

Within a couple of percent. Hand formulas like this are your best friends. They take two minutes, and they catch wrong units, wrong materials and wrong boundary conditions.

#### Heat and the Mesh
Temperature has its own boundary layer. For air it's a bit thicker than the velocity one, but for water ($Pr \approx 7$) it's thinner, roughly by $Pr^{1/3}$. So a mesh that's fine for drag may be too coarse for heat transfer. Aim for $y^+ \approx 1$ or below, and check the grid convergence of *heat flux* itself.

**Conjugate heat transfer (CHT)** solves conduction in the solid and convection in the fluid together, joined at the surface. It's the right tool for heat sinks, where metal carries heat to the fins and air takes it away.

> **Try It Yourself (10 mins):** Redo the plate example with water at 0.5 m/s, 10 cm from the edge, using $\nu = 1.0\times10^{-6}$ m²/s, $Pr = 7$ and $k = 0.6$ W/(m·K). Find $h$. How does it compare with air?

---

### 31. Compressible Flow: When Air Fights Back

Above about Mach 0.3, density changes stop being negligible. Near and above Mach 1, they take over.

#### What's Different
Information travels at the speed of sound. A slow plane's pressure waves run ahead and "warn" the air to move aside. A supersonic one outruns its own warnings, so the air finds out all at once, in a **shock wave**. A shock is astonishingly thin, only a few times the distance a molecule travels between collisions, and pressure, density and temperature jump through it.

For a **normal shock** (perpendicular to the flow) at Mach 2 in air, theory gives exact jumps:

$$
\frac{p_2}{p_1} = 4.5,\qquad
\frac{\rho_2}{\rho_1} = 2.67,\qquad
\frac{T_2}{T_1} = 1.69,\qquad
Ma_2 = 0.58
$$

Those are perfect test cases. Your code should reproduce them.

#### What Changes in the Solver
- **No pressure Poisson equation.** Pressure comes from the equation of state. Everything is *hyperbolic*: waves moving at finite speed.
- **Conservation form isn't optional** (remember Section 12).
- **Fluxes come from a Riemann solver.** At each face, the left and right states differ. What waves come out of that jump? Roe, HLLC and AUSM are popular approximate answers. The simplest is **Rusanov**: average the two fluxes and add just enough diffusion for the fastest wave.
- **The time step follows sound.** $\Delta t \le \Delta x/(|u| + c)$. That makes compressible codes painfully slow for gentle flows, because they chase sound waves you don't care about. (**Low-Mach preconditioning** exists to fix that.)

#### The Classic Test: Sod's Shock Tube
A tube has high-pressure gas on the left and low-pressure gas on the right, with a membrane between. Pop it. Three waves appear, and there's an exact solution to compare with. The heart of `code/sod.py` is short:

```python
def solve(n=400, t_end=0.2, cfl=0.5):
    x = (np.arange(n) + 0.5) / n
    rho = np.where(x < 0.5, 1.0, 0.125)
    p = np.where(x < 0.5, 1.0, 0.1)
    q = np.array([rho, 0 * x, p / (G - 1)])
    t = 0.0
    while t < t_end:
        g = np.pad(q, ((0, 0), (1, 1)), mode="edge")
        rho, u, p = primitive(g)
        s = np.abs(u) + np.sqrt(G * p / rho)          # fastest wave in each cell
        dt = min(cfl / n / s.max(), t_end - t)
        a = np.maximum(s[:-1], s[1:])
        f = flux(g)
        face = 0.5 * (f[:, :-1] + f[:, 1:]) - 0.5 * a * (g[:, 1:] - g[:, :-1])
        q = q - dt * n * np.diff(face, axis=1)
        t += dt
    return x, primitive(q)
```

![Density along the shock tube. The exact solution has a smooth rarefaction, a contact jump and a shock. The 100-cell dotted curve smears all three and the 400-cell dashed curve is closer.](figures/fig11_sod.svg)

*Figure 10. Sod's shock tube. More cells sharpen every feature.*

```text
n=  100  L1 density error = 0.02432
n=  400  L1 density error = 0.01093
n= 1600  L1 density error = 0.00450
```

With *four times* the cells, the error only drops by a factor of 2.2 to 2.4. The formal order is one, but jumps spoil even that. So shocks deserve **adaptive mesh refinement**, which puts cells where the jumps are.

> [!NOTE]
> **Shock capturing smears a shock over a few cells.** The real one is far thinner than any practical cell. That's fine, as long as you know the drawn thickness is your grid's, not nature's.

> **Try It Yourself (5 mins):** The speed of sound in room air is about 343 m/s. For flow at 10 m/s and 1 mm cells, compare the largest explicit time step for a compressible solver with that of an incompressible one ($C = 1$ in both). How many times more steps does the compressible one take?

---

### 32. Lattice Boltzmann: The Other Road

Everything so far started from Navier–Stokes and chopped it up. The **lattice Boltzmann method (LBM)** starts somewhere else entirely and arrives at the same place.

#### Imagine Tiny Parcels Hopping on a Grid
Put a grid over space. At each node, keep a few numbers describing how much fluid is moving in each of a few allowed directions. In 2D the standard is nine: stay put, four sideways, four diagonal (called **D2Q9**). Then repeat two steps:

1. **Collide.** At each node, nudge the nine numbers toward their natural balance, the *equilibrium*.
2. **Stream.** Each number hops to the neighbor it's pointing at.

That's it. No pressure equation and no global solve. Add up the nine numbers and you have density. Add them up weighted by direction and you have momentum. Do the mathematics (the Chapman–Enskog expansion) and the averages obey the Navier–Stokes equations, for low Mach numbers. The viscosity is set by how quickly you relax toward equilibrium, through the time constant $\tau$:

$$
\nu = \frac{1}{3}\left(\tau - \frac12\right)\quad\text{(lattice units)}
$$

Even walls are charming. Whatever hits one goes back the way it came, called **bounce-back**, and that gives no-slip.

#### It Really Works
`code/lbm_cavity.py` solves the same cavity at $Re = 100$ in about 60 lines:

```text
LBM 128x128: tau=0.884 steps=19000 31.7 s
max|du| vs Ghia = 0.0050  rms = 0.0024
min u = -0.21071   Mach number of the lid = 0.173
```

Two methods with *nothing* in common in their code agree on the flow to within about 1.5% (our Navier–Stokes solver's minimum on the same grid is −0.2137). Independent agreement like that is stronger evidence than either result alone. Part of the gap is probably LBM's slight compressibility. That error grows as Mach squared, and our lid runs at Mach 0.17.

#### When to Choose It

| LBM shines | LBM struggles |
| :--- | :--- |
| GPUs: every node talks only to its neighbors | High-speed, strongly compressible flow |
| Horribly complex shapes, such as porous rock or foam | Thin boundary layers, since grids are usually cubes |
| Unsteady flow and LES-style runs | Quick steady-state answers |
| Multiphase and complex fluids | Memory (many numbers per node) |

Names to know: **OpenLB** and **Palabos** are open-source; **FluidX3D** is very fast on ordinary graphics cards and free for *non-commercial* use only; **PowerFLOW** is a commercial code used in the car industry.

> **Try It Yourself (10 mins):** In our run, the lattice lid speed is 0.1, $n = 128$ and $Re = 100$. Compute $\nu$ in lattice units, then $\tau$, and check it against the output. As $\tau$ approaches 0.5, viscosity goes to zero and this simple version gets unstable. What $\tau$ would $Re = 10{,}000$ need on the same grid?

## Part 5: Doing It for Real

### 33. Verification vs. Validation

Two words that sound the same and aren't. Mixing them up is the quickest way to lose an argument with an experienced engineer.

- **Verification: are we solving the equations right?** It's a *mathematics* question. Are there bugs? Is the mesh fine enough? You compare with exact solutions and with your own finer grids.
- **Validation: are we solving the right equations?** It's a *physics* question. You compare with experiments.

```mermaid
flowchart TD
  A["Reality"] -->|"choose physics"| B["Mathematical model"]
  B -->|"discretize and code"| C["Computer solution"]
  C -->|"VERIFICATION: exact solutions, grid convergence"| B
  C -->|"VALIDATION: compare with experiments"| A
```

The order matters. If you validate first, a mesh error and a model error can cancel, and you'll congratulate yourself on a coincidence. Section 20 showed a cousin of that, when errors partly canceled and the coarsest grid matched Ghia best.

And that Ghia comparison was *verification*, since it's one computation against another. No water was involved. The cylinder's Strouhal number was closer to validation, because part of the published data comes from real cylinders in real flow.

#### Verify the Code: The Order-of-Accuracy Test
The gold standard is to take a problem with an exact solution and check that the error shrinks *at the rate it should*. Our solver passes. The **Taylor–Green vortex** is a set of decaying swirls that solves the full Navier–Stokes equations exactly, and it fits in our box if the walls are slippery:

```text
n=  16  max error in u = 1.357e-03
n=  32  max error in u = 3.389e-04  order 2.00
n=  64  max error in u = 8.470e-05  order 2.00
n= 128  max error in u = 2.117e-05  order 2.00
```

A textbook 2.00 every time. This is *much* stronger evidence than a nice-looking picture, since nearly any bug, such as a wrong sign or a misplaced half cell, breaks the order.

No exact solution? Make one. In the **method of manufactured solutions**, you invent a formula, put it into the equations, and whatever's left over becomes a source term you add to the code. Then your invented formula *is* the exact solution.

#### Validate the Model: The Error Budget
When simulation and experiment differ, the cause can be any of these:

| Source | Examples | How to estimate it |
| :--- | :--- | :--- |
| **Discretization** | Mesh, time step | Grid study, GCI |
| **Iteration** | Stopped too soon | Tighter tolerance; watch the quantity itself |
| **Input data** | Inlet speed, material properties, geometry tolerances | Vary them and see |
| **Model form** | RANS closure, "assumed steady" | Try alternatives, compare with experiments |
| **The experiment** | Sensors, tunnel walls | Published uncertainty |

Standards bodies publish formal procedures. ASME's V&V 20 is the one written for CFD and heat transfer. The core idea is modest: *a difference smaller than the combined uncertainties tells you nothing, and one that's larger tells you the model is wrong.*

> [!IMPORTANT]
> **Validated for what?** "This code is validated" is not a complete sentence. A setup that nails attached flow over a wing at small angles may fail completely at stall. Validation belongs to a *range of conditions and a quantity of interest*, not to a piece of software.

> **Try It Yourself (10 mins):** Label each as verification or validation: (1) comparing pipe-flow output with the exact parabola; (2) comparing a car's drag with a wind tunnel; (3) comparing results on three meshes; (4) comparing a room-airflow model with smoke tests. Then: a simulation gives $C_d = 0.312 \pm 0.006$ and the experiment $0.305 \pm 0.005$. Is there evidence the model is wrong?

---

### 34. Post-Processing, and Pretty Pictures That Lie

CFD stands for "colorful fluid dynamics", goes the old joke. Here's a pair of colorful pictures. Same flow, same color scale, same smooth shading.

![Two smooth-looking maps of speed in the cavity at Reynolds number 1000, one from a 16 by 16 grid and one from 128 by 128. Both look plausible, but the minimum centerline velocity is minus 0.258 on the coarse grid and minus 0.382 on the fine one.](figures/fig09_pretty_picture.svg)

*Figure 11. Both look like fluid dynamics. One is wrong by a third.*

The left one, from just 256 cells, has a nice round vortex and a bright jet. It gets the peak return speed wrong by about a third. *Smooth interpolation hides the cells.* The picture will always look smooth, because the plotting software makes it smooth.

#### How to Look Honestly
1. **Show the cells.** Turn off interpolation at least once. If you see big blocks where the action is, you know where to refine.
2. **Plot lines, not only colors.** A velocity profile through the wake, or pressure along a surface, shows errors that a color map hides.
3. **Report numbers with uncertainty.** "Drag fell from 0.324 ± 0.003 to 0.311 ± 0.003" beats any picture.
4. **Label the scale,** say what's plotted, and keep the *same* range when comparing designs. Auto-scaling can make two different flows look identical, or two identical flows look different.
5. **Choose an honest color map.** Rainbow maps create fake edges where nothing happens, and they're hard to read for the many people with color-vision deficiency. Use viridis or cividis for plain quantities, and a two-sided map such as purple–orange for things with a meaningful zero.

#### What to Plot

| You want to see | Plot |
| :--- | :--- |
| Where the fluid goes | **Streamlines** |
| Where it separates | Wall shear stress direction, surface streamlines |
| Vortices | **Q-criterion** or λ₂ surfaces, or vorticity |
| Forces | Pressure coefficient $C_p = (p - p_\infty)/(\tfrac12\rho U^2)$ |
| Mesh trouble | y+, cell size, residuals *drawn in space* |

> [!CAUTION]
> **Streamlines aren't particle paths** when the flow is unsteady. Streamlines are a snapshot of directions at one instant. Smoke in a tunnel shows a *streakline*. In steady flow they coincide; in a vortex street they look completely different.

**ParaView** is the standard free tool for all this. Its working style is a pipeline of filters. Load data, slice it, add streamlines, compute a new quantity, and save the pipeline so that you can apply it to the next run.

> **Try It Yourself (10 mins):** Plot the cavity's speed at $n = 16$ twice with matplotlib's `pcolormesh`, once with `shading="gouraud"` and once with `shading="nearest"`. Show both to a friend and ask which simulation is better. (They're the same data.)

---

### 35. The Tool Landscape

You've built the engine. Here's the car market, as checked in December 2026.

#### Solvers

| Tool | What it is | License and student access |
| :--- | :--- | :--- |
| **OpenFOAM** | General finite-volume toolbox, two lines (Section 24) | Free, GPL. No limits |
| **SU2** | Compressible-flow and shape-optimization code with roots in aerospace. Version 8.6.0 is from October 2026 | Free, open source (LGPL) |
| **Ansys Fluent** | The best-known commercial CFD package. Ansys is now part of Synopsys | Free Ansys Student version, Windows only, with fluid models limited to 1 million cells or nodes; for verified students and educators, educational use only |
| **Simcenter STAR-CCM+** (Siemens) | Integrated commercial CFD, strong in automotive and marine. Version 2612 came out in December 2026 | Free student version, with limits on model size and data export |
| **COMSOL Multiphysics** | Finite-element package that's at its best when physics couple. Version 6.4 was current when checked | Campus and classroom licenses; its licensing page lists no free student version. Ask your department |
| **XFOIL** | Mark Drela's classic for 2D airfoils at low speed | Free, open source |

#### Around the Solver

| Tool | Job | License |
| :--- | :--- | :--- |
| **Gmsh** | Meshing, with scripting and a Python interface. Version 5.0.0 was released on 18 December 2026 | Free, GPL |
| **ParaView** | 3D visualization. Version 6.2.1 is from November 2026 | Free, open source |
| **FreeCAD** | Geometry; add-ons exist for driving OpenFOAM | Free, open source |

Limits, versions and eligibility change often. **Read the current terms before you install,** and don't use a student license for paid work. These licenses are for learning.

#### Which Should You Learn?
- **Curious, or on no budget:** OpenFOAM plus ParaView. It's harder at first, but you see everything it does, and the skill travels anywhere.
- **Aiming for a job in industry:** whichever commercial code your target employers use. Learn it through the student version. Employers hire for judgment (Part 5), not for knowing where a button is.
- **Coupled physics, with heat, structures or electromagnetics:** look at COMSOL if your school has it.
- **Airfoils:** start with XFOIL. It's instant, and it's often better than a badly meshed RANS run.

> [!TIP]
> **Free isn't costless and expensive isn't correct.** Every tool here can give a beautiful wrong answer. The habits in Sections 21, 33 and 37 are worth more than any license.

> **Try It Yourself (15 mins):** Look up the current student terms for two of the commercial tools above. Note the size limit, how long the license lasts, and what you may not do with it. Has anything changed since this table was written?

---

### 36. GPUs and Machine Learning, Honestly

#### Why GPUs Changed the Math
CFD solvers are usually limited not by arithmetic but by **memory bandwidth**, because they stream huge arrays past the processor. High-end graphics processors move memory many times faster than typical CPUs, so well-written CFD codes run dramatically faster on them for the same power.

The commercial codes have followed. Fluent has a native multi-GPU solver with support for NVIDIA and AMD hardware, STAR-CCM+ can use GPUs too, and LBM codes were practically made for them.

Before you buy anything, ask three questions:

1. **Is *my* physics supported on the GPU?** The GPU versions often cover a subset of models.
2. **Does my case fit in GPU memory?** Mesh size hits that wall first.
3. **What's the comparison?** "50 times faster" than *what*? One CPU core? An old server? Compare equal cost or equal energy.

Single precision is another trap. It halves memory traffic, and it's often fine, but pressure solves and tiny differences can need double. Test it like any other numerical choice. *(The "Pro Enough" Guide to Modern GPU Design explains why the hardware behaves this way.)*

#### Machine-Learned Surrogates
Now the hot topic. Train a neural network on thousands of finished simulations, and it can predict a new one in seconds. The main ideas:

| Approach | The idea | Reality check |
| :--- | :--- | :--- |
| **Surrogate models** | Learn geometry → pressure and drag from a library of CFD runs | Useful *inside* the range of its training data |
| **Neural operators** (e.g. Fourier neural operators) | Learn the map from inputs to whole fields | Fast; errors can build up over long simulated times |
| **Physics-informed networks (PINNs)** | Train a network to satisfy the equations directly | Interesting for sparse data and inverse problems; often slower than a normal solver for ordinary forward runs |
| **Learned closures** | Keep the solver, learn the turbulence model | Promising; tends to generalize poorly |

Where it works, it really works. In weather forecasting, with decades of consistent data and an endless supply of similar problems, learned models run operationally alongside physics-based ones. In car design, tools such as NVIDIA's open-source **PhysicsNeMo** (formerly Modulus) and open datasets such as **DrivAerML** make it practical to build a rapid drag estimator for shapes *like the ones it was trained on*.

And here's the cold shower. In 2024, Nick McGreivy and Ammar Hakim reviewed papers claiming that machine learning beat standard solvers on fluid-type equations. In *Nature Machine Intelligence* they reported that 60 of 76 such papers, 79%, compared against a **weak baseline**, for example a solver that was needlessly slow or far more accurate than needed. They also found signs that negative results go underreported.

#### Questions to Ask Any AI-CFD Pitch
- What was it compared with, at *equal accuracy*?
- Does the test set contain anything really different from the training set?
- Does the prediction conserve mass?
- How do I know when it's wrong?
- Does the quoted cost include the thousands of simulations it learned from?

**Our take:** use surrogates to explore lots of variations quickly, then confirm the winners with real CFD and the final design with a test. A network that has only seen sedans has no idea that it doesn't know about trucks.

> **Try It Yourself (10 mins):** A surrogate cost 2,000 simulations of 10 hours each to train and answers in 1 second. How many designs must you evaluate before it beats just running the simulations? What extra cost is missing from that sum?

---

### 37. How a Pro Runs a CFD Job

Here's the whole craft as a routine. Copy it for your first real project.

**1. Start from the decision.** "Simulate the bike helmet" isn't a goal. "Is vent design B at least 3% lower in drag than A at 40 km/h?" is. It tells you what to compute and how accurately. If your uncertainty is 5%, you can't answer it, and it's better to know before you start.

**2. Estimate first.** Reynolds, Mach, boundary-layer thickness, a drag coefficient from a handbook. When the simulation arrives, you need something to be surprised by.

**3. Decide on paper.** Domain, boundary conditions, steady or not, turbulence model. Write a reason next to each.

**4. Get an ugly answer fast.** A coarse mesh finds the wrong units, the flipped inlet and the missing wall in ten minutes instead of ten hours.

**5. Check the balances.** Mass in equals mass out? Forces settled? Heat in equals heat out? A mass imbalance above a fraction of a percent of the through-flow needs an explanation.

**6. Refine deliberately.** One thing at a time, as Priya did with the cylinder. Track the *number you care about*, not only residuals.

**7. Compare with reality** as near to your case as you can find.

**8. Write it down.** Someone, probably you in six months, will need to redo this.

#### When Is It Converged?
Not when residuals hit $10^{-3}$ because a tutorial said so. For a steady run, look for all three: residuals have dropped by several orders of magnitude, *your quantity of interest has gone flat*, and the global balances close. For an unsteady one, discard the start-up, then average over enough cycles that the average stops moving.

#### A One-Page Report Template

| Item | Example |
| :--- | :--- |
| Question | Does the new vent reduce drag by at least 3%? |
| Physics | Steady, incompressible, RANS k-ω SST; reasons |
| Domain and conditions | Sketch, with every edge labeled |
| Mesh | Cell counts on three grids, first-cell y+, growth rate |
| Numerics | Second-order upwind; code and version |
| Convergence | Plot of drag against iteration; balances |
| Uncertainty | GCI, plus the spread between two turbulence models |
| Validation | Closest published case, and the difference |
| Answer | The number, its error band, and what it doesn't cover |
| Files | Where the case lives, in version control |

> [!TIP]
> **Differences are more reliable than absolutes.** CFD often predicts the *change* between two similar designs better than either value alone, since many errors are common to both and cancel. That only works if the mesh, models and settings are the same for both, and it fails if one of them separates and the other doesn't.

> **Try It Yourself (20 mins):** Take the object you chose in Section 1. Fill in the first four rows of the report template for it, with real numbers for size, speed and Reynolds number.

---

### 38. "My Simulation Blew Up (or Converged to Nonsense)," Now What?

First, breathe. Everyone's simulations blow up. Then be systematic, and **change one thing at a time**.

#### First Five Minutes
1. **Read the log from the top.** The first warning matters. The last line is just where it finally died.
2. **Find where it went bad.** Plot the last good step and look for the biggest velocity. One cell? A corner? The outlet? A whole region?
3. **Check the units.** Is the geometry in millimeters and the solver in meters? Print the bounding box. This one gets everybody.
4. **Compute your numbers.** Reynolds number, largest Courant number, diffusion number.
5. **Ask what changed** since it last worked. (You do have it in Git, right?)

```mermaid
flowchart TD
  A{"What happened?"} -->|"exploded at once"| C["Units, boundaries, bad cells"]
  A -->|"exploded later"| D["Time step, outflow, scheme"]
  A -->|"never settles"| F["Really unsteady? Else mesh, relaxation"]
  A -->|"converged but wrong"| H["Balances, units, domain, grid, then model"]
```

#### It Exploded

| Symptom | Likely cause | Try |
| :--- | :--- | :--- |
| NaN in the first few steps | Wrong units, zero or missing viscosity, impossible boundary conditions, inside-out cells | Print the setup; check the mesh; start from rest and ramp up the inlet |
| Checkerboard pattern that grows | Time step over the limit | Cut the time step by 4. If it now lives, it was stability |
| Fine for a while, then blows up at one spot | A bad cell or a sharp corner | Look at that cell; fix the mesh |
| Blows up as vortices reach the exit | Outflow reflecting or backflow | Move the outlet, use convective or backflow-safe conditions |
| Stable only with upwinding | Under-resolved gradients, or a real problem hidden | Refine there, use a limited scheme; don't stop at first order |
| Turbulence quantities go negative or huge | Unrealistic inlet values, steep gradients | Recompute $k$, $\omega$ and $\nu_t/\nu$; use upwind for those at first |

You can watch this happen. Our cavity at $n = 32$, $Re = 100$ has a diffusion limit of $\Delta t = 0.0244$. A run at 0.020 converges quietly. A run at 0.026 is full of NaN by its first check, at step 200. Six thousandths of a time unit between an answer and garbage.

#### It Won't Settle
- **Residuals flat but high.** A few bad cells, or relaxation that's too aggressive. Draw the residual in space to see where it lives.
- **Residuals oscillate regularly.** The flow is trying to tell you it's unsteady. Believe it.
- **Residuals are fine, but drag is still drifting.** You stopped too early. Keep going until the drag itself is flat.
- **Results depend on the starting guess.** Some flows truly have more than one steady state, especially near stall. That's physics, and it needs reporting.

#### It Converged to Nonsense
This is the dangerous one, since nothing complains. Run down this list:

1. **Does mass balance?** Does energy?
2. **Is the sign right?** Does pressure rise where flow stops? Is drag positive?
3. **Is it the right size?** Stagnation pressure should be about $\tfrac12\rho U^2$. For air at 30 m/s that's 540 Pa. If yours is 540,000, it's units.
4. **Pressure or pressure over density?** Incompressible OpenFOAM solvers use $p/\rho$. Forget it and air forces are off by a factor of 1.2, and water by 1,000.
5. **Reference values.** Was the drag coefficient computed with the right area and speed?
6. **Is it symmetric when it shouldn't be,** or the other way around?
7. **Did y+ land where you planned?**
8. **Is it the domain?** Move the boundaries, as in Section 23.
9. **Only now, blame the turbulence model.**

> [!IMPORTANT]
> **Bisect toward something that works.** Go back to the simplest version that behaves: laminar, 2D, coarse, first-order, a box. Add one complication at a time. The step where it breaks *is* the diagnosis. It feels slow, and it's nearly always the fastest way.

#### Asking for Help
Forums are full of kind experts and unanswerable questions. Give them the physics and Reynolds number, the code and version, the mesh size and a picture *with cells showing*, the boundary conditions, the first error in the log, and what you've already tried. Half the time, writing that post solves the problem.

#### You're Pro Enough Now
You've read the Navier–Stokes equations term by term, predicted a scheme's error with a calculator, built a solver, tested it against a benchmark *and caught the benchmark's own error*, put a number on your uncertainty, and tracked a 4% discrepancy down to an inlet that was too close. That's not a beginner's list.

The software will keep changing. The habits won't: estimate first, conserve everything, refine deliberately, compare with something real, and never trust a picture that doesn't come with an error bar.

> **Try It Yourself (15 mins):** Cause a crash on purpose. In `code/`, run the following, then find the largest `dt` that survives, to two significant figures. Which of the three limits from Section 11 does it match?
> ```python
> from cavity import solve_cavity
> for dt in (0.016, 0.020, 0.022, 0.024, 0.026):
>     try:
>         u, v, p, h, steps = solve_cavity(32, 100, dt=dt)
>         print(dt, "ok, steps:", steps)
>     except FloatingPointError as err:
>         print(dt, err)
> ```

## Appendix A: The "Pro Enough" CFD Cheat Sheet

#### Dimensionless Numbers

| Number | Formula | Use |
| :--- | :--- | :--- |
| Reynolds | $Re = UL/\nu$ | Laminar or turbulent; matching flows |
| Mach | $Ma = U/c$ | Incompressible below about 0.3 |
| Prandtl | $Pr = \nu/\alpha$ | Thermal vs. velocity boundary layer |
| Strouhal | $St = fL/U$ | Shedding frequency; about 0.2 for many cylinders |
| Courant | $C = U\Delta t/\Delta x$ | At most 1 for simple explicit schemes |
| Diffusion | $d = \nu\Delta t/\Delta x^2$ | At most 1/2, 1/4, 1/6 in 1D, 2D, 3D |
| Nusselt | $Nu = hL/k$ | Heat transfer vs. conduction |

#### The Equations (Incompressible, Constant Properties)

| Law | Equation |
| :--- | :--- |
| Mass | $\nabla\cdot\mathbf{u} = 0$ |
| Momentum | $\partial_t\mathbf{u} + (\mathbf{u}\cdot\nabla)\mathbf{u} = -\nabla p/\rho + \nu\nabla^2\mathbf{u} + \mathbf{g}$ |
| Energy | $\partial_t T + \mathbf{u}\cdot\nabla T = \alpha\nabla^2 T + q/(\rho c_p)$ |
| Pressure (projection) | $\nabla^2 p = (\rho/\Delta t)\,\nabla\cdot\mathbf{u}^*$ |

#### Schemes at a Glance

| Scheme | Order | Personality |
| :--- | :--- | :--- |
| First-order upwind | 1 | Robust, smears; adds viscosity $\tfrac12 a\Delta x(1-C)$ |
| Centered + forward Euler | 2 / 1 | Unstable for pure advection; needs $\Delta t \le 2\nu/(u^2+v^2)$ |
| Lax–Wendroff | 2 | Sharp, wiggles near jumps |
| Limited / TVD | 2 where smooth | The everyday choice |
| Backward Euler | 1 in time | Always stable, blurs time |
| BDF2, Crank–Nicolson | 2 in time | Unsteady work |

#### Near-Wall Meshing

| Step | Formula |
| :--- | :--- |
| Friction estimate, turbulent plate | $c_f \approx 0.026/Re_x^{1/7}$ |
| Friction velocity | $u_\tau = U\sqrt{c_f/2}$ |
| First point | $y = y^+\nu/u_\tau$ (cell height is $2y$ if cell-centered) |
| Layer thickness | Laminar $5x/\sqrt{Re_x}$; turbulent $0.37x/Re_x^{1/5}$ |
| Target | $y^+ \approx 1$ to resolve; 30–300 for wall functions |
| Growth | About 1.2 per layer |

#### Turbulence Inputs

| Quantity | Formula |
| :--- | :--- |
| Kinetic energy | $k = \tfrac32(UI)^2$ |
| Dissipation | $\varepsilon = C_\mu^{3/4}k^{3/2}/\ell$ |
| Specific dissipation | $\omega = \sqrt{k}/(C_\mu^{1/4}\ell)$ |
| Eddy viscosity | $\nu_t = k/\omega = C_\mu k^2/\varepsilon$, with $C_\mu = 0.09$ |

#### Grid Convergence (Three Grids, Constant Ratio r)

| Step | Formula |
| :--- | :--- |
| Observed order | $p = \ln\left(\frac{f_3-f_2}{f_2-f_1}\right)/\ln r$ |
| Extrapolated value | $f_1 + (f_1-f_2)/(r^p-1)$ |
| Fine-grid GCI | $1.25\,\lvert (f_2-f_1)/f_1\rvert/(r^p-1)$ |
| Asymptotic check | $GCI_{23}/(r^p\,GCI_{12}) \approx 1$ |

#### Useful Property Values (About 20 °C, 1 Atmosphere)

| | Density (kg/m³) | $\nu$ (m²/s) | $Pr$ | Sound speed (m/s) |
| :--- | :--- | :--- | :--- | :--- |
| Air | 1.2 | $1.5\times10^{-5}$ | 0.71 | 343 |
| Water | 998 | $1.0\times10^{-6}$ | 7 | 1,480 |

#### Pre-Flight Checklist

| Check | Done? |
| :--- | :--- |
| The question, the number and the needed accuracy are written down | |
| Hand estimate made; Re and Ma computed | |
| Geometry units and bounding box confirmed | |
| Every boundary labeled, with a reason | |
| Mesh check passed; first-cell y+ planned | |
| Time step within the limits, or implicit and still resolving the physics | |
| Mass (and energy) balance closes | |
| Quantity of interest is flat or statistically steady | |
| Three grids, with GCI reported | |
| Domain size and time step tested | |
| Compared with an experiment or benchmark | |
| Case files in version control | |

## Appendix B: The "Pro Enough" Glossary

### A
- **Adams–Bashforth 2 (AB2):** a second-order explicit time scheme that uses the current and previous right-hand sides.
- **Adaptive mesh refinement (AMR):** adding cells automatically where the solution changes quickly, and removing them elsewhere.
- **Advection:** transport of something by the moving fluid. Often called convection.
- **Algebraic multigrid (AMG):** multigrid that builds its coarse levels from the matrix alone, with no need for a neat grid.
- **Ansys Fluent:** a widely used commercial CFD package.
- **Aspect ratio:** a cell's longest dimension over its shortest.
- **ASME V&V 20:** a published standard for verification and validation in CFD and heat transfer.
- **Asymptotic range:** grids fine enough that error shrinks at the scheme's expected rate.
- **AUSM:** a family of flux formulas for compressible flow.

### B
- **Backflow:** fluid re-entering through an outlet.
- **Backward Euler:** a first-order implicit time scheme, stable for any time step on diffusion.
- **BDF2:** a second-order implicit time scheme using two earlier time levels.
- **BGK collision:** the simplest lattice Boltzmann collision rule, with one relaxation time.
- **BiCGStab:** an iterative solver for non-symmetric linear systems.
- **Blockage:** the fraction of a channel or tunnel taken up by the object, which speeds up the flow around it.
- **blockMesh / checkMesh:** OpenFOAM's basic mesh builder and its mesh inspector.
- **Bounce-back:** the lattice Boltzmann way to make a no-slip wall.
- **Boundary condition:** what you specify at the edges of the domain.
- **Boundary layer:** the thin region near a wall where velocity climbs from zero to the outer speed.
- **Boussinesq approximation:** in buoyant flow, treating density as constant except in the gravity term.
- **Boussinesq hypothesis:** in turbulence, modeling Reynolds stresses with an eddy viscosity.
- **Buffer layer:** the zone from y+ of about 5 to 30, where neither simple wall law holds.
- **Burgers' equation:** a 1D model equation with nonlinear advection and diffusion.

### C
- **Cavity, lid-driven:** a box of fluid with one sliding wall; a standard test problem.
- **Cell:** one small control volume of a mesh.
- **Cell Reynolds number (Péclet number):** velocity times cell size over viscosity.
- **CFD:** computational fluid dynamics.
- **CFL condition:** the Courant–Friedrichs–Lewy requirement that information not outrun the numerical stencil.
- **Chapman–Enskog expansion:** the mathematics linking lattice Boltzmann to Navier–Stokes.
- **Checkerboard:** a cell-to-cell zigzag, from instability or from storing pressure and velocity at the same points without a fix.
- **Closure problem:** averaging leaves more unknowns than equations, so something must be modeled.
- **COMSOL Multiphysics:** a commercial finite-element package for coupled physics.
- **Conjugate gradient (CG):** a fast iterative solver for symmetric positive-definite systems.
- **Conjugate heat transfer (CHT):** solving heat in solids and fluids together.
- **Conservation form:** writing equations with derivatives of fluxes, so that nothing leaks between cells.
- **Contact discontinuity:** a jump in density with equal pressure and velocity on both sides.
- **Continuity equation:** conservation of mass.
- **Control volume:** a box in space for which you balance inflow, outflow and change.
- **Convective outflow:** an outlet condition that carries the flow straight out.
- **Couette flow:** flow between two plates, one of them sliding.
- **Coupled solver:** one that solves velocity and pressure in a single system.
- **Courant number (C):** cells crossed per time step.
- **Crank–Nicolson:** a second-order implicit time scheme.

### D
- **D2Q9:** a 2D lattice Boltzmann grid with nine directions.
- **DES (detached-eddy simulation):** RANS near walls, LES away from them.
- **Diffusion:** spreading by molecular motion or friction.
- **Diffusion number (d):** viscosity times time step over cell size squared.
- **Direct forcing:** imposing a solid by resetting velocities inside it at each step.
- **Discretization:** replacing continuous equations with arithmetic on a finite set of values.
- **Dispersion (numerical):** waves of different length traveling at different wrong speeds, seen as wiggles.
- **Divergence:** net outflow per unit volume.
- **DNS (direct numerical simulation):** resolving every eddy, with no turbulence model.
- **Drag coefficient ($C_d$):** drag divided by dynamic pressure times area.
- **DrivAerML:** an open dataset of car aerodynamics simulations for machine learning.

### E
- **Eddy viscosity ($\nu_t$):** the extra viscosity used to stand in for turbulent mixing.
- **Energy cascade:** the hand-off of energy from large eddies to small ones.
- **Equation of state:** the link between pressure, density and temperature.
- **Euler equations:** Navier–Stokes without viscosity and heat conduction.
- **Explicit scheme:** new values computed directly from old ones.

### F
- **Far field:** a distant boundary representing undisturbed flow.
- **Finite difference method (FDM):** derivatives replaced with differences between grid points.
- **Finite element method (FEM):** the solution built from simple shape functions.
- **Finite volume method (FVM):** cell averages updated by fluxes through faces.
- **FluidX3D:** a fast lattice Boltzmann code for GPUs, free for non-commercial use.
- **Flux:** the amount of something crossing a surface per unit time (and usually per unit area).
- **foamRun:** the Foundation OpenFOAM program that runs solver modules.
- **Forced convection:** heat transfer in flow driven by a fan, pump or wind.
- **Forward Euler:** the simplest first-order explicit time step.
- **FreeCAD:** a free CAD program.
- **Friction velocity ($u_\tau$):** the square root of wall shear stress over density.
- **Frontier:** a supercomputer at Oak Ridge National Laboratory.
- **FTCS:** forward-time, centered-space; unstable for pure advection.

### G
- **Gauss–Seidel:** like Jacobi, but using new values as soon as they're available.
- **GCI (Grid Convergence Index):** a standard error band from a grid study.
- **Ghost cell:** an imaginary cell outside the domain that makes a boundary condition work.
- **Git:** a version-control system; ideal for text-based CFD cases.
- **GMRES:** an iterative solver for general linear systems.
- **Gmsh:** a free mesh generator.
- **Godunov's theorem:** linear schemes that create no new wiggles are at most first-order accurate.
- **GPL / LGPL / AGPL:** open-source licenses with share-alike terms of different reach.
- **GPU (graphics processing unit):** a massively parallel processor with high memory bandwidth.
- **Growth rate:** the size ratio between neighboring cells.

### H
- **HVAC:** heating, ventilation and air conditioning.
- **HLLC:** a popular approximate Riemann solver.

### I
- **icoFoam:** OpenFOAM's classic solver for unsteady, laminar, incompressible flow.
- **IMEX:** treating some terms implicitly and others explicitly.
- **Immersed boundary method:** representing a solid on a grid that doesn't fit its shape.
- **Implicit scheme:** new values depend on each other, so each step solves a system.
- **Incompressible flow:** flow in which density changes are negligible.
- **Inflation layers (prism layers):** thin cells stacked on a wall.

### J
- **Jacobi iteration:** the simplest iterative linear solver.

### K
- **k (turbulent kinetic energy):** half the mean square of the velocity fluctuations. In heat transfer, the same letter is thermal conductivity.
- **k-ε, k-ω:** two-equation RANS turbulence models.
- **Kármán vortex street:** the alternating vortices behind a bluff body.
- **Kinematic viscosity ($\nu$):** dynamic viscosity over density.
- **Kolmogorov length ($\eta$):** the size of the smallest eddies.

### L
- **Laminar:** smooth, orderly flow.
- **Lattice Boltzmann method (LBM):** simulating fluid with populations that collide and stream on a grid.
- **Law of the wall:** the near-universal velocity profile near a wall in wall units.
- **Lax–Wendroff scheme:** a second-order scheme for advection.
- **Lax–Wendroff theorem:** a conservative scheme that converges does so to a valid solution of the conservation law.
- **LES (large-eddy simulation):** computing large eddies and modeling small ones.
- **Lift coefficient ($C_l$):** lift divided by dynamic pressure times area.
- **limitedLinear:** an OpenFOAM scheme that is centered where smooth and upwind near jumps.
- **Limiter:** a switch that reduces a scheme's order near jumps to prevent wiggles.
- **Log layer:** the region where velocity grows with the logarithm of wall distance.
- **Low-Mach preconditioning:** a fix that lets compressible solvers handle slow flow.

### M
- **Mach number (Ma):** speed over the speed of sound.
- **Manufactured solutions, method of:** testing a code with an invented exact solution and matching source term.
- **matplotlib:** a Python plotting library.
- **Mesh (grid):** the set of cells that fills the domain.
- **Modified equation:** the equation a numerical scheme really solves, errors included.
- **Multipass:** a tool that runs Ubuntu virtual machines, used here for OpenFOAM on a Mac.
- **Multigrid:** a solver that removes errors using a ladder of coarser grids.

### N
- **NaN (not a number):** what's left after arithmetic fails; a sign of blow-up.
- **Natural convection:** flow driven by buoyancy.
- **Navier–Stokes equations:** conservation of momentum for a viscous fluid, usually with continuity.
- **Neural operator:** a machine-learning model that maps input fields to solution fields.
- **Newtonian fluid:** one whose stress is proportional to its rate of strain.
- **No-slip condition:** fluid at a wall moves with the wall.
- **Non-orthogonality:** the angle between a face's normal and the line joining cell centers.
- **Normal shock:** a shock perpendicular to the flow.
- **Numerical diffusion:** artificial smearing caused by a scheme.
- **NumPy / SciPy:** Python libraries for arrays and scientific computing.
- **Nusselt number (Nu):** convective heat transfer relative to conduction.

### O
- **OpenFOAM:** a free, open-source CFD toolbox, in OpenCFD and Foundation versions.
- **OpenLB, Palabos:** open-source lattice Boltzmann codes.
- **Order of accuracy (p):** the power of cell size with which error shrinks.

### P
- **ParaView:** a free scientific visualization program.
- **Periodic boundary:** what leaves one side enters the other.
- **PhysicsNeMo:** NVIDIA's open-source framework for physics-based machine learning, formerly Modulus.
- **paraFoam:** the OpenFOAM command that opens a case in ParaView.
- **PIMPLE:** PISO inside SIMPLE-style outer loops.
- **PINN (physics-informed neural network):** a network trained to satisfy the equations.
- **PISO:** pressure-implicit with splitting of operators, for unsteady flow.
- **Poiseuille flow:** pressure-driven flow between plates or in a pipe, with a parabolic profile.
- **Poisson equation:** the Laplacian of something equals a source; here, for pressure.
- **Potential flow:** ideal flow with no viscosity or rotation.
- **PowerFLOW:** a commercial lattice Boltzmann code.
- **Prandtl number (Pr):** momentum diffusion over heat diffusion.
- **Preconditioner:** a cheap approximate solve that speeds up an iterative method.
- **Pressure coefficient ($C_p$):** pressure difference over dynamic pressure. In heat transfer, lowercase $c_p$ is specific heat.
- **Projection method:** predict velocity without pressure, then project it onto divergence-free fields.

### Q
- **Q-criterion:** a measure for showing vortices, positive where rotation beats strain.

### R
- **RANS:** Reynolds-averaged Navier–Stokes; solving for the mean flow with all turbulence modeled.
- **Rarefaction:** an expansion wave in a gas.
- **Rayleigh number (Ra):** the strength of buoyancy against viscosity and heat diffusion.
- **Residual:** what's left when the current solution is put into the discrete equations.
- **Reynolds number (Re):** inertia over viscosity.
- **Reynolds stress:** momentum transport by turbulent fluctuations.
- **Rhie–Chow interpolation:** a face-velocity correction that prevents pressure checkerboards.
- **Richardson extrapolation:** estimating the zero-spacing answer from several grids.
- **Riemann solver:** a formula for the flux between two different states.
- **Roe, Rusanov:** two approximate Riemann solvers, one detailed and one simple.
- **Runge–Kutta:** multi-stage explicit time schemes.

### S
- **Separation:** a boundary layer leaving the surface.
- **Shock:** a very thin jump in pressure, density and temperature.
- **SIMPLE:** semi-implicit method for pressure-linked equations, for steady flow.
- **Simcenter STAR-CCM+:** a commercial CFD package from Siemens.
- **simpleFoam:** OpenFOAM's classic steady, incompressible, turbulent solver.
- **Skewness:** a measure of how distorted a cell is.
- **Slip wall:** a wall that blocks flow without friction.
- **Smoothed-particle hydrodynamics (SPH):** simulating fluid with moving particles instead of a mesh.
- **Sod's shock tube:** a standard compressible-flow test.
- **Solver:** the program, or part of one, that computes the solution.
- **Spalart–Allmaras:** a one-equation RANS model from aerospace.
- **Sparse matrix:** a matrix that's mostly zeros.
- **Spectral method:** representing the solution with global waves or polynomials.
- **SST (shear stress transport):** Menter's blend of k-ω and k-ε.
- **Staggered (MAC) grid:** pressure at centers and velocities on faces.
- **Stagnation point:** where flow comes to rest on a surface.
- **Steady:** not changing in time.
- **Stokes flow:** very slow flow in which inertia is negligible.
- **Streakline / streamline:** a dye trace / a curve that follows the velocity at one instant.
- **Streamfunction ($\psi$):** a function whose contours are streamlines in 2D incompressible flow.
- **Strouhal number (St):** dimensionless frequency.
- **SU2:** an open-source CFD and optimization code.
- **Surrogate model:** a fast approximation trained on slower simulations.

### T
- **Taylor–Green vortex:** an exact decaying-vortex solution used to test codes.
- **Thermal diffusivity ($\alpha$):** how quickly heat spreads.
- **Turbulence intensity (I):** velocity fluctuation over mean speed.
- **Turbulent:** chaotic flow with eddies of many sizes.
- **TVD (total variation diminishing):** a property of schemes that create no new wiggles.

### U
- **Under-relaxation:** accepting only part of each change to keep an iteration stable.
- **Upwinding:** using information from the direction the flow comes from.
- **uv:** a fast Python package and environment tool.

### V
- **V-cycle:** one trip down and back up multigrid's ladder.
- **Validation:** checking the model against reality.
- **Verification:** checking that the equations are solved correctly.
- **Viscosity:** a fluid's resistance to being sheared.
- **Viscous sublayer:** the layer closest to the wall, below y+ of about 5.
- **Von Neumann analysis:** testing stability by following single waves.
- **Vorticity:** local spin of the fluid.

### W
- **Wall function:** a formula that bridges the near-wall region.
- **Wall-modeled LES:** LES with a model in place of near-wall resolution.
- **WSL (Windows Subsystem for Linux):** a way to run Linux programs on Windows.

### X
- **XFOIL:** a free program for low-speed 2D airfoils.

### Y
- **y+ (y-plus):** wall distance in viscous units.

## Appendix C: Where to Learn More

#### Books
- **John D. Anderson Jr., *Computational Fluid Dynamics: The Basics with Applications*.** The friendliest on-ramp, with patient derivations of the equations.
- **H. K. Versteeg and W. Malalasekera, *An Introduction to Computational Fluid Dynamics: The Finite Volume Method*.** The standard student text for what commercial codes do.
- **Joel H. Ferziger, Milovan Perić and Robert L. Street, *Computational Methods for Fluid Dynamics*.** The next step up, and a long-time favorite of people who write solvers.
- **Suhas V. Patankar, *Numerical Heat Transfer and Fluid Flow*.** Short, old and wonderfully clear, by one of the inventors of SIMPLE.
- **F. Moukalled, L. Mangani and M. Darwish, *The Finite Volume Method in Computational Fluid Dynamics*.** Connects the theory to OpenFOAM and MATLAB code.
- **Randall J. LeVeque, *Finite Volume Methods for Hyperbolic Problems*.** The one for shocks, limiters and conservation.
- **Stephen B. Pope, *Turbulent Flows*.** The graduate reference on turbulence.
- **Timm Krüger and co-authors, *The Lattice Boltzmann Method: Principles and Practice*.** The clearest introduction to LBM.
- **William L. Oberkampf and Christopher J. Roy, *Verification and Validation in Scientific Computing*.** Everything in Section 33, done thoroughly.

#### Papers and Benchmarks from This Guide
- **U. Ghia, K. N. Ghia and C. T. Shin,** "High-Re solutions for incompressible flow using the Navier-Stokes equations and a multigrid method", *Journal of Computational Physics* 48 (1982), 387–411.
- **O. Botella and R. Peyret,** "Benchmark spectral results on the lid-driven cavity flow", *Computers & Fluids* 27 (1998), 421–433.
- **R. Lim and D. Sheen,** "Nonconforming finite element method applied to the driven cavity problem", arXiv:1502.04217. Tabulates several cavity benchmarks side by side.
- **C. H. K. Williamson,** "Oblique and parallel modes of vortex shedding in the wake of a circular cylinder at low Reynolds numbers", *Journal of Fluid Mechanics* 206 (1989).
- **N. McGreivy and A. Hakim,** "Weak baselines and reporting biases lead to overoptimism in machine learning for fluid-related partial differential equations", *Nature Machine Intelligence* 6 (2024).

#### Websites and Data
- **[NASA's grid convergence tutorial](https://www.grc.nasa.gov/www/wind/valid/tutorial/spatconv.html):** the GCI example our code reproduces.
- **[Turbulence Modeling Resource](https://tmbwg.github.io/turbmodels/):** exact definitions of turbulence models, with test cases. It began at NASA Langley and has moved to this address.
- **[Johns Hopkins Turbulence Databases](https://turbulence.pha.jhu.edu/):** real DNS data you can query.
- **[CFD Online](https://www.cfd-online.com/):** the long-running wiki and forums. Someone has already had your error message.
- **[OpenFOAM Foundation](https://openfoam.org/)** and **[OpenCFD's OpenFOAM](https://www.openfoam.com/):** downloads and user guides for each line.
- **[SU2](https://su2code.github.io/), [Gmsh](https://gmsh.info/), [ParaView](https://www.paraview.org/):** all with good tutorials.

#### Courses and Video
- **CFD Python: the 12 Steps to Navier–Stokes** (Lorena Barba's group): free Jupyter notebooks that build up a solver. The perfect companion to Parts 2 and 3.
- **Fluid Mechanics 101** (YouTube, Aidan Wimshurst): clear explanations of what commercial solvers do inside.
- **Steve Brunton** (YouTube): fluid dynamics, turbulence and data-driven methods.
- **The National Committee for Fluid Mechanics Films:** black-and-white classics from the 1960s, hosted by MIT. Still the best way to *see* a boundary layer.

#### Sibling Guides
The Pro Enough guides to *Calculus*, *Differential Equations*, *Linear Algebra*, *Physics*, *Python*, *Statistics*, *Linux* and *Modern GPU Design* all connect to this one. Find them at [proenough.com/guides](https://proenough.com/guides/).

## Appendix D: Answers to the Try It Yourself Problems

**1.** Your own object. A typical answer for a mug: heat lost per second; weigh or measure temperature over time; a simulation may leave out evaporation, which matters a lot.

**2.** At 32 × 32, `min u` is −0.20893, against −0.21279 at 64 × 64. The coarser run takes a fraction of the time. (Section 21 puts the grid-independent value near −0.21404.)

**3.** $Re_x = 0.5\times0.2/10^{-6} = 100{,}000$. $\delta \approx 5\times0.2/\sqrt{100{,}000} = 3.2$ mm, so about 16 cells.

**4.** (1) The model is 10 times smaller, so the speed must be 10 times higher: 250 m/s. (2) $Ma = 250/343 = 0.73$. (3) The tunnel flow would be strongly compressible while the real one isn't. Options include a bigger model, a pressurized or cooled tunnel, water, or accepting a lower $Re$ after showing that the result has stopped depending on it.

**5.** $\partial u/\partial x = 2x$, so $\partial v/\partial y = -2x$ and $v = -2xy$. Check: $2x - 2x = 0$.

**6.** Only $\nu\,\partial^2u/\partial y^2 = 0$ survives. So $u = Uy/H$, a straight line, and the shear stress is $\mu U/H$ everywhere, including at the bottom plate.

**7.** (1) Stokes flow, since $Re = 10^{-3}\times10^{-4}/10^{-6} = 0.1$. (2) Euler. (3) RANS. (4) LES or a hybrid such as DES.

**8.** One-sided errors are 0.0411 and 0.0208, a factor of 1.98. Centered errors are 0.000900 and 0.000225 in size, a factor of 4.0. First order and second order, as promised.

**9.** At $c = 1$ the range is 0 to 1 and the answer is exact, since each value moves exactly one cell. At $c = 1.1$ values reach about $\pm1.4\times10^{13}$. The weight $1 - C$ is now −0.1, so it's no longer an average, and errors grow.

**10.** $\nu_{\text{num}} = 0.0025\times0.1 = 0.00025$. The peak is $0.05/\sqrt{0.0025 + 0.001} = 0.845$. The program gives 0.844.

**11.** Diffusion 0.0153, CFL 0.0039, Euler + central 0.001. The last one wins. With the 0.8 margin, $\Delta t = 0.0008$ and reaching $t = 60$ takes 75,000 steps.

**12.** The shock moves at $(3 + 1)/2 = 2$. With 1 on the left and 3 on the right, fast fluid runs away from slow fluid. The gap fills with a smooth, spreading ramp (a rarefaction), and there's no shock.

**13.** Accuracy wants $1/(20\times50) = 0.001$ s. $C \le 1$ allows $0.002/10 = 0.0002$ s. For an explicit solver the CFL limit decides. An implicit one could take the larger step.

**14.** At the cells: always 0, so the gradient looks perfectly flat. At the faces: $-100, +100, -100, \dots$, so the zigzag is obvious.

**15.** Two doublings from 255. Jacobi: about $120{,}903\times16 \approx 1.9$ million sweeps, which at 5 ms is about 9,700 s, or 2.7 hours. CG: about $636\times4 \approx 2{,}500$ iterations.

**16.** $U = 100\times10^{-6}/0.002 = 0.05$ m/s. One time unit is $L/U = 0.04$ s, so $t = 20$ is 0.8 s.

**17.** Ghost $= 2(1) - 0.7 = 1.3$. Gradient $= (1.3 - 0.7)/(1/64) = 38.4$.

**18.** The largest divergence is about 38 rather than $10^{-14}$. Without pressure nothing turns the fluid at the right wall, so $v$ stays exactly zero and fluid is created near one top corner and destroyed near the other.

**19.** The center is at $x = 0.500$ for $Re = 1$, 0.516 for $Re = 10$ and 0.617 for $Re = 100$. At very low $Re$ the flow is left–right symmetric. Advection breaks the symmetry.

**20.** $u$ agrees better (worst difference 0.0030, against 0.0133 for $v$). Extra cells belong in the thin layers along the right wall and under the lid.

**21.** Differences 0.0120 and 0.0040, ratio 3, so $p = \ln3/\ln2 = 1.58$ and $r^p = 3$. Extrapolated: $0.3200 - 0.0040/2 = 0.3180$. $GCI = 1.25\times(0.0040/0.3200)/2 = 0.78\%$. A 1% difference is barely larger than the error band, so refine further, or show that the *difference* is grid-converged.

**22.** $600\times400 = 240{,}000$ cells. Three arrays at 8 bytes is about 5.8 MB. In 3D, 200 cells deep, it's 48 million cells.

**23.** St is about 0.181 with height 8 and 0.170 with height 20. The tunnel's blockage is 10%, so no. Correct for blockage or use a smaller cylinder.

**24.** `Euler` is forward/backward time stepping (Section 13; here it's implicit), `Gauss linear` is centered finite volume (Sections 8–9), `PCG` is preconditioned conjugate gradient (Section 15), and `PISO` is Section 14.

**25.** $2^{9/4} = 4.8$ times the cells. With the time step, cost grows like $Re^3$, so 8 times. Ten times the Reynolds number costs 1,000 times as much, about ten doublings, or 20 years.

**26.** $k = 0.00135$ m²/s², $\omega = 6.7$ s⁻¹, $\nu_t = 2.0\times10^{-4}$ m²/s, so $\nu_t/\nu \approx 13$. For the 5% case, $\varepsilon = 0.09\times3.375\times335 = 102$ m²/s³.

**27.** $Re_x = 10^6$, $c_f = 0.00361$, $u_\tau = 0.085$ m/s, $y = 11.8$ µm, cell height 23.5 µm.

**28.** Seen from the van, the air *and the road* move backward at 25 m/s, so the road is a no-slip wall moving at 25 m/s. A stationary road would grow its own thick boundary layer, partly choking the flow under the van.

**29.** The 28th layer is $25\times1.2^{27} \approx 3{,}400$ µm $= 3.4$ mm, and the stack is about 20.5 mm. A 1 mm cell on top would be a sudden shrink by a factor of 3.4. Start the outer mesh at around 3–4 mm, or stop the layers earlier.

**30.** $Re_x = 50{,}000$, $Nu_x = 0.332\times223.6\times1.913 = 142$, $h = 142\times0.6/0.1 \approx 850$ W/(m²·K), about 60 times the value for air.

**31.** Compressible: $0.001/(10 + 343) = 2.8\times10^{-6}$ s. Incompressible: $0.001/10 = 10^{-4}$ s. About 35 times more steps.

**32.** $\nu = 0.1\times128/100 = 0.128$ and $\tau = 3\times0.128 + 0.5 = 0.884$, matching the output. For $Re = 10{,}000$, $\nu = 0.00128$ and $\tau = 0.504$, uncomfortably close to 0.5.

**33.** (1) Verification. (2) Validation. (3) Verification. (4) Validation. The difference is 0.007, and the combined uncertainty is $\sqrt{0.006^2 + 0.005^2} = 0.0078$. No evidence that the model is wrong, and no proof that it's right.

**34.** Same data, so neither is better. If your friend preferred the smooth one, that's the lesson.

**35.** Depends on when you check. Go by the vendor's page, not by this guide.

**36.** Training cost 20,000 hours, and each evaluation saves about 10 hours, so break-even is about 2,000 designs. Missing: training the network, preparing the data, and the real simulations you'll run to confirm the winners.

**37.** Your own case. Check that the Reynolds number is computed with the length you named.

**38.** 0.024 survives and 0.025 doesn't. It matches the diffusion limit, $(1/32)^2/(4\times0.01) = 0.0244$.
