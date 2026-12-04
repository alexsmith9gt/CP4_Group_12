import numpy as np
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.animation import FuncAnimation

BIG_M = 1 #kg
SMALL_M = 0.5 #kg
L = 0.4 # m
B = 0.01 #Ns/m
G = 9.8 #m/s^2
BOTH_M = BIG_M + SMALL_M # (M+m) kg

'''
x1 = x
x2 = x_dot
x3 = x_double_dot

th1 = theta
th2 = theta_dot
th3 = thetat_double_dot
'''

def get_x3(x2, th1, th2, f=0): # f = external force F (default 0 = no controller, Q1)
    numerator = (
        (f)
        - (B*x2)
        - ((BOTH_M)*G*np.tan(th1))
        + (SMALL_M*L*(th2**2)*np.sin(th1))
    )
    denominator = (
        (SMALL_M*((np.cos(th1))**2))
        - (BOTH_M)
    )
    x3 = G*np.tan(th1) - (numerator/denominator)
    return x3

def get_th3(x2, th1, th2, f=0): # f = external force F (default 0 = no controller, Q1)
    numerator = (
        (f)
        - (B * x2)
        - ((BOTH_M)*G*np.tan(th1))
        + (SMALL_M*L*(th2**2)*np.sin(th1))
    )
    denominator = (
        (SMALL_M*L*np.cos(th1))
        - (BOTH_M*L/np.cos(th1))
    )
    th3 = numerator/denominator
    return th3
def fun(t,v):
    x1 = v[0]
    x2 = v[1]
    th1 = v[2]
    th2 = v[3]
    x3 = get_x3(x2, th1, th2)
    th3 = get_th3(x2, th1, th2)
    return_vec = [x2, x3, th2, th3]
    return return_vec


time_span = (0,5)
t_points = np.linspace(0,5,1000)
x1_o = 0 # m
x2_o = 0 # m/s
th1_o = np.deg2rad(5) # rad
th2_o = 0 # rad/sec
initial_conditions= [x1_o, x2_o, th1_o, th2_o]
result = solve_ivp(fun,
                   time_span,
                   initial_conditions,
                   t_eval = t_points)


x = result.y[0]
theta = result.y[2]

fig, ax = plt.subplots(1,2, figsize=(9,7))
ax[0].plot(t_points, x)
ax[0].set_xlabel("Time(s)")
ax[0].set_ylabel('x')
ax[0].grid()
ax[0].set_title('Inverted Pendulum Cart Position vs Time')


ax[1].plot(t_points, np.rad2deg(theta))
ax[1].set_xlabel("Time(s)")
ax[1].set_ylabel('degrees')
ax[1].grid()
ax[1].set_title('Inverted Pendulum on Cart Angle vs Time')
plt.show()




fig, ax = plt.subplots()
# Cart rectangle
cart_width = 0.3
cart_height = 0.2
wheel_radius = cart_width/12

cart = plt.Rectangle(xy=(0, 2*wheel_radius), width=cart_width, height=cart_height)
left_wheel = plt.Circle(xy=(0+cart_width/6, wheel_radius), radius=wheel_radius)
right_wheel = plt.Circle(xy=(0+5*cart_width/6, wheel_radius), radius=wheel_radius)
ax.add_patch(cart)
ax.add_patch(left_wheel)
ax.add_patch(right_wheel)
rod, = ax.plot([], [], 'o-', linewidth=3)
mass, = ax.plot([], [], 'o', markersize=12)


def update(frame):
    # Cart position and pendulum angle at this time
    cart_x = x[frame]
    angle = theta[frame]

    # Move cart and wheels
    cart_bl_x = cart_x - cart_width/2 #x value of bottom left corner of cart
    cart.set_xy((cart_bl_x, 2*wheel_radius))
    left_wheel.set_center((cart_bl_x + cart_width/6, wheel_radius))
    right_wheel.set_center((cart_bl_x + 5*cart_width/6, wheel_radius))

    # Connection between cart and rod
    pivot_x = cart_x
    pivot_y = 2*wheel_radius + cart_height

    # position of the mass on the end of the rod
    mass_x = pivot_x + L*np.sin(angle)
    mass_y = pivot_y + L*np.cos(angle)

    # Update rod and mass
    rod.set_data([pivot_x, mass_x], [pivot_y, mass_y])
    mass.set_data([mass_x], [mass_y])


    return cart, left_wheel, right_wheel, rod, mass

animation = FuncAnimation(fig, update, frames=range(len(x)), interval=10, blit=True)

ax.set_title("Inverted Pendulum Gif Without Controller")
ax.set_xlim(-0.6, 0.6)
ax.set_ylim(-0.3, 0.8)
ax.plot([-0.6, 0.6], [0,0]) # bottom line
ax.set_aspect('equal')
ax.set_xlabel("x(m)")
ax.set_ylabel("y(m)")
ax.grid()
plt.show()

# For saving the gif rather than showing it:
# animation.save("q_1_uncontrolled.gif", writer="pillow", fps=15)
# plt.close(fig)

# =====================================================================
# CODE FOR QUESTION 2: FEEDBACK CONTROLLER USING X POSITION AND X DOT VELOCITY
#====================================================================

from scipy.signal import place_poles # Claude advised to import this scipy function to place the poles used to pick the gains

#Using small angle approximation sin(theta) ~ theta, cos(theta) ~ 1, and theta(dot)^2 ~ 0
A_lin = np.array([
    [0, 1,                 0,                         0],
    [0, -B/BIG_M,          -SMALL_M*G/BIG_M,          0],
    [0, 0,                 0,                         1],
    [0, B/(BIG_M*L),       BOTH_M*G/(BIG_M*L),        0],
])
B_lin = np.array([[0], [1/BIG_M], [0], [-1/(BIG_M*L)]]) 

# Pendulum poles: fast (wn = 10 rad/s, zeta = 0.8) to beat the +6.06 rad/s unstable pole
# Cart poles: slower (wn = 1.8 rad/s, zeta = 0.83) so the cart drifts back to x = 0 gently
#Establish poles and solve for system parameters
DESIRED_POLES = [-8+6j, -8-6j, -1.5+1j, -1.5-1j]
#using place_poles
K_GAINS = -place_poles(A_lin, B_lin, DESIRED_POLES).gain_matrix[0]
KX, KV, KP, KD = K_GAINS # cart position, cart velocity, angle, angular velocity gains

print("Open-loop poles  :", np.round(np.linalg.eigvals(A_lin), 3))
print("Closed-loop poles:", np.round(np.linalg.eigvals(A_lin + B_lin @ K_GAINS.reshape(1, 4)), 3))
print(f"Kx = {KX:.2f} N/m, Kv = {KV:.2f} N*s/m, Kp = {KP:.2f} N/rad, Kd = {KD:.2f} N*s/rad")

def controller(v):
    x1, x2, th1, th2 = v
    f = (KX*x1 + KV*x2 + KP*th1 + KD*th2)  
    return f

#cart position x
#car vel xdot
#angle theta
#angle thetadot

def fun_q2(t, v):
    #Recycled from q1 except F comes from the controller instead of 0
    x1 = v[0]
    x2 = v[1]
    th1 = v[2]
    th2 = v[3]
    f = controller(v)
    x3 = get_x3(x2, th1, th2, f)
    th3 = get_th3(x2, th1, th2, f)
    return_vec = [x2, x3, th2, th3]
    return return_vec

rng = np.random.default_rng(seed=7) #fixed seed so random stays fixed for testing
q2_initial_angles = list(rng.uniform(0, 10, size=3)) + [10.0]

#consulted claude for some of this code, paticularly the line where the force history is tracked in the array while
#essentially loop for each angle, saving results for plots and animation
q2_results = []
for th0_deg in q2_initial_angles:
    ic_q2 = [0, 0, np.deg2rad(th0_deg), 0] # x, x_dot, theta, theta_dot
    result_q2 = solve_ivp(fun_q2, time_span, ic_q2, t_eval = t_points, max_step = 0.005) # small steps to resolve the fast transient
    f_q2 = np.array([controller(result_q2.y[:, k]) for k in range(len(t_points))]) # force history
    q2_results.append((th0_deg, result_q2.y, f_q2))
    max_th = np.max(np.abs(np.rad2deg(result_q2.y[2])))
    print(f"theta0 = {th0_deg:5.2f} deg | max|theta| = {max_th:5.2f} deg | "
          f"max|x| = {np.max(np.abs(result_q2.y[0])):.3f} m | max|F| = {np.max(np.abs(f_q2)):5.2f} N | "
          f"{'PASS' if max_th < 20 else 'FAIL'}")

#not very familiar with matplotlib so asked claude to help create the graph
fig, ax = plt.subplots(3, 1, figsize=(9, 10), sharex=True)
for th0_deg, y_q2, f_q2 in q2_results:
    ax[0].plot(t_points, np.rad2deg(y_q2[2]), label=f"θ0 = {th0_deg:.2f}°")
    ax[1].plot(t_points, y_q2[0], label=f"θ0 = {th0_deg:.2f}°")
    ax[2].plot(t_points, f_q2, label=f"θ0 = {th0_deg:.2f}°")
ax[0].axhline(20, color='r', linestyle='--', label='±20° limit') # requirement bounds
ax[0].axhline(-20, color='r', linestyle='--')
ax[0].set_ylim(-25, 25)
ax[0].set_ylabel('degrees')
ax[0].set_title('Inverted Pendulum Angle vs Time With Controller')
ax[1].set_ylabel('x (m)')
ax[1].set_title('Cart Position vs Time With Controller')
ax[2].set_ylabel('F (N)')
ax[2].set_title('Control Force vs Time')
ax[2].set_xlabel("Time(s)")
for a in ax:
    a.grid()
    a.legend(loc='upper right', fontsize=8)
fig.tight_layout()
plt.show()

#also asked for more matplotlib help plot on the graph
x_q2 = q2_results[-1][1][0]      # cart position, worst case (10 deg)
theta_q2 = q2_results[-1][1][2]  # pendulum angle, worst case (10 deg)

fig, ax = plt.subplots()
cart_q2 = plt.Rectangle(xy=(0, 2*wheel_radius), width=cart_width, height=cart_height)
left_wheel_q2 = plt.Circle(xy=(0+cart_width/6, wheel_radius), radius=wheel_radius)
right_wheel_q2 = plt.Circle(xy=(0+5*cart_width/6, wheel_radius), radius=wheel_radius)
ax.add_patch(cart_q2)
ax.add_patch(left_wheel_q2)
ax.add_patch(right_wheel_q2)
rod_q2, = ax.plot([], [], 'o-', linewidth=3)
mass_q2, = ax.plot([], [], 'o', markersize=12)

#recycled q1 code
def update_q2(frame):
    # Cart position and pendulum angle at this time
    cart_x = x_q2[frame]
    angle = theta_q2[frame]

    # Move cart and wheels
    cart_bl_x = cart_x - cart_width/2 #x value of bottom left corner of cart
    cart_q2.set_xy((cart_bl_x, 2*wheel_radius))
    left_wheel_q2.set_center((cart_bl_x + cart_width/6, wheel_radius))
    right_wheel_q2.set_center((cart_bl_x + 5*cart_width/6, wheel_radius))

    # Connection between cart and rod
    pivot_x = cart_x
    pivot_y = 2*wheel_radius + cart_height

    # position of the mass on the end of the rod
    mass_x = pivot_x + L*np.sin(angle)
    mass_y = pivot_y + L*np.cos(angle)

    # Update rod and mass
    rod_q2.set_data([pivot_x, mass_x], [pivot_y, mass_y])
    mass_q2.set_data([mass_x], [mass_y])


    return cart_q2, left_wheel_q2, right_wheel_q2, rod_q2, mass_q2

animation_q2 = FuncAnimation(fig, update_q2, frames=range(len(x_q2)), interval=10, blit=True)

ax.set_title("Inverted Pendulum Gif With Controller")
ax.set_xlim(-0.6, 0.6)
ax.set_ylim(-0.3, 0.8)
ax.plot([-0.6, 0.6], [0,0]) # bottom line
ax.set_aspect('equal')
ax.set_xlabel("x(m)")
ax.set_ylabel("y(m)")
ax.grid()
plt.show()

# saves gif
