            # if skip:
            #     matrix.fl1 = 0
            #     matrix.fl2 = 0
            #     skip = False
            # else:
            #     skip = True

            trialTime = matrix.time % 15
            if trialTime >= 5 and trialTime <= 10:
                matrix.fl1 = 50
                matrix.fl2 = 50

                matrix.valveNum = 1
                # if valveSwitch:
                #     valveSwitch = False
                # else:
                #     matrix.valveNum = valveNum
                
            else:
                matrix.fl1 = 0
                matrix.fl2 = 0

                matrix.valveNum = 1                
                # if not valveSwitch:
                #     # valveNum = (valveNum + 1) % 8
                #     if valveNum == 2:
                #         valveNum = 8
                #     else:
                #         valveNum = 2
                #     matrix.valveNum = valveNum
                #     valveSwitch = True
                # else:
                #     matrix.valveNum = valveNum                    
                

