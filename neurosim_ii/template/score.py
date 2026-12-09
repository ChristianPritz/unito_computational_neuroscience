#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Nov 20 14:28:23 2025

@author: christian
"""

import numpy as np 



def scoring_output(stats):
    
        # rule one: similarblocks
        
  
        #unpackaing stats
        s1,s2,s3 = stats[0]
        e1,e2,e3 = stats[1]
        
        
        
        triphasic = len(s1)==len(s2) == len(s3) 
        multiple = len(s1)>1 
        
        if triphasic and multiple:     
            
            delta12 = np.array(s1)-np.array(s2)
            s1_before_s2 = np.all(delta12 < 0)
            
            delta23 = np.array(s2)-np.array(s3)
            s2_before_s3 = np.all(delta23 < 0)
            
        
            order = s1_before_s2 and s2_before_s3   
        
            deltaSE12 = np.array(s2)-np.array(e1)
            delay = np.all(deltaSE12 > 5/1000)
            
        else:
            multiple,s1_before_s2,s2_before_s3,order,delay = False,False,False,False,False
            
        score = np.sum(np.array([triphasic,multiple, s1_before_s2, s2_before_s3, order, delay]) + 0) #the 0 converts everything to int

            
        return score