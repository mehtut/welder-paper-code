with open('/global/homes/e/ebercosh/Python/WELDER/hadisd_station_info_v343_2025f.txt') as f, \
     open('/global/homes/e/ebercosh/Python/WELDER/hadisd_station_info_v343_2025f.csv', 'w') as out:
    out.write('STATION,LATITUDE,LONGITUDE,UNKNOWN\n')
    for line in f:
        out.write(','.join(line.split()) + '\n')
print('Done!')
