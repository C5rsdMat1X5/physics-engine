import pygame as pg
import numpy as np


def draw_body(surface, body):
    pos = body.pos
    radius = body.radius
    color = body.color
    shape = body.shape

    if shape == "circle":
        center = (int(pos[0]), int(pos[1]))
        pg.draw.circle(surface, color, center, int(radius))
    else:
        points = body.get_global_vertices()
        pg.draw.polygon(surface, color, points.tolist())


def draw_all(surface, bodies):
    for body in bodies:
        draw_body(surface, body)
