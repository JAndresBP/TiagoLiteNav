"""tiagolite_navigation controller."""

from controller import Robot, Supervisor
import numpy as np
import math
from matplotlib import pyplot as plt
from scipy import signal

# create the Robot instance.
robot = Supervisor()
timestep = int(robot.getBasicTimeStep())

#define devices
max_speed = 6.28

left_wheel = robot.getDevice('wheel_left_joint')
left_wheel.setPosition(np.inf)

right_wheel = robot.getDevice('wheel_right_joint')
right_wheel.setPosition(np.inf)

lidar = robot.getDevice('Hokuyo URG-04LX-UG01')
lidar.enable(timestep)
lidar.enablePointCloud()

gps = robot.getDevice('gps')
gps.enable(timestep)

compass = robot.getDevice('compass')
compass.enable(timestep)

#define display and map structure
display = robot.getDevice('display')

p_map = np.zeros((500,600))


#define trajectory
marker = robot.getFromDef('MARKER')
marker_trans = marker.getField('translation')
path = [(0.6,0.3,-0.01),(0.6,-3.17,-0.01),(-1.75,-3.17,-0.01),(-1.75,-1.5,-0.01),(-1.75,0.3,-0.01),(0.6,0.3,-0.01)]

#define helper variable
index = 0
index1 = 0
rho = [0,0,0,0,0]
angles=np.linspace(2*np.pi/3,-2*np.pi/3,667)
dir = 1
prevIndex = 0
prevAlpha1 = 0

#define robot state
robot_state = {
    'x': 0,
    'y': 0,
    'theta': 0,
    'rws':0,
    'lws':0
}

#function to map world coordinates to map pixels
def world2map(xw,yw):
    x = xw + 2.5
    y = yw - 1.9
    px = math.ceil( 100 * x ) 
    py = math.ceil(-100 * y )

    px = 0 if px < 0 else (499 if px > 499 else px)
    py = 0 if py < 0 else (599 if py > 599 else py)
    return [px,py]


# Main loop:
while robot.step(timestep) != -1:
    # Read the sensors:
        
    compass_values = compass.getValues()
    gps_values = gps.getValues()

    robot_state['x'] = gps_values[0]
    robot_state['y'] = gps_values[1]
    robot_state['theta'] = np.arctan2(compass_values[0],compass_values[1])

    ranges = np.array(lidar.getRangeImage())
    
    
    # Process sensor data here.
    target = path[index]
    marker_trans.setSFVec3f(list(target))

    #calculate rho error
    rho_x = target[0]-robot_state['x']
    rho_y = target[1]-robot_state['y']
    rho[0] = np.sqrt(rho_x**2 + rho_y**2)
    
    #select next marker in the path
    if(rho[0] < 0.4):
        
        #When the robot gose from marker one to maker 0, 
        #Change the direction
        #show the configuration map
        if (index == 0 and prevIndex == 1):
            dir = -dir
            kernerl = np.ones((59,59))
            cmap = signal.convolve2d(p_map,kernerl,mode='same')
            cspace = cmap > 0.9
            np.save('cspace',cspace)
            plt.imshow(cspace)
            plt.show()

        #When the robot reach the last waypoint.
        #Change the direction
        if (index == 5 and prevIndex == 4):
            dir = -dir
        
        prevIndex = index
        index = index + dir
        
        
    #calculate alpha error
    alpha1 = np.arctan2(rho_y,rho_x)
    alpha = alpha1 - robot_state['theta']

    #manage arctan2 non linearity
    if(alpha > np.pi):
        alpha = alpha - 2*np.pi
    if(alpha < -np.pi):
        alpha = alpha + 2*np.pi

    #print(alpha1,alpha, robot_state['theta'])

    # kp1 = 5
    # kp2 = 1.5
    # ki1 = 0.05

    # define a PI controller
    kp1 = 5
    kp2 = 2
    ki1 = 0.05

    #when alpah error is too big. use a controller to reduce the alpha error first
    if(alpha > np.pi/3 or alpha < -np.pi/3):
        kp1 = 2
        kp2 = 0
        ki1 = 0

    # kp1 = max_speed * 1.75
    # kp2 = max_speed * 0.6
    # ki1 = 0.05

    #calculate speeds
    lws = -kp1*alpha + kp2*rho[0] + ki1*(sum(rho)) 
    rws = kp1*alpha + kp2*rho[0] + ki1*(sum(rho))

    rho[4] = rho[3]
    rho[3] = rho[2]
    rho[2] = rho[1]
    rho[1] = rho[0]

    robot_state["lws"] = max(min(lws,max_speed),-max_speed)
    robot_state["rws"] = max(min(rws,max_speed),-max_speed)

    # Enter here functions to send actuator commands, like:
    left_wheel.setVelocity(robot_state['lws'])
    right_wheel.setVelocity(robot_state['rws'])

    #Generate map
    #ignore bad sensor data
    ranges[ranges == np.inf] = 1000
    ranges[ranges < 0.3] = 1000

    # Prepare sensor data
    L_l = np.array([ranges*np.cos(angles), ranges*np.sin(angles), np.ones(667,)])[:,80:587]

    # Define robot to world transformation matrix
    w_T_r = np.array([
        [np.cos(robot_state["theta"]), -np.sin(robot_state["theta"]), robot_state["x"]],
        [np.sin(robot_state["theta"]),  np.cos(robot_state["theta"]), robot_state["y"]],
        [                           0,                             0,       1]
    ])
    
    # define sensor to robot ransformation matrix (because the sensor is displaced respect to robot origin)
    r_T_l = np.array([
        [1,0,0.202],
        [0,1,0],
        [0,0,1],
    ])

    # Calculate sensor dara repect world coordinate systems
    L_w = w_T_r @ r_T_l @ L_l

    #convert world coordinates to map coordinates
    px, py = world2map(robot_state["x"],robot_state["y"])
    
    # draw robot trajectory
    display.setColor(0xFF0000)
    display.drawPixel(px,py)
    
    # draw a probabilistic map
    rows,columns = L_w.shape
    for i in range(columns):
        lx, ly = world2map(L_w[0,i], L_w[1,i])
        p_map[lx,ly] = p_map[lx,ly] + 0.01 if p_map[lx,ly] < 1 else 1
        v = int(p_map[lx,ly]*255)
        color = (v*256**2 + v*256+v)
        display.setColor(color)
        display.drawPixel(lx,ly)

    pass

# Enter here exit cleanup code.
