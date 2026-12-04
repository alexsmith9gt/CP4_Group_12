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

def get_x3(x2, th1, th2):
    f = 0 # external force F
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

def get_th3(x2, th1, th2):
    f = 0 # external force F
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